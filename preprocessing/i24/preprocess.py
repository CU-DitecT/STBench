"""I-24 MOTION -> per-segment average vehicle count, flow and speed in 5 s bins.

Run from the repository root:

    python -m preprocessing.i24.preprocess [--config preprocessing/i24/config.yaml]

The aggregation stages are the pNEUMA pipeline's (preprocessing/pneuma).
Stages (slow ones are cached under paths.interim_dir):
  1. check the raw files against raw_checksums.sha256
  2. downsample every day to 1 Hz and 5 Hz (road coordinates on a local plane)
  3. 5 Hz samples to segments in road coordinates (assign.py): mainline by
     milepost; ramps only inside their designated areas (network/ramp_areas.csv)
  4. camera gaps: per day, stretches of each mainline segment where flow drops
     below its section's level (vehicles lost between cameras) are left out;
     ramps, and the mainline alongside a ramp area, count as observed
  5. Edie aggregation in 5 s bins over the observed parts; time trimmed where
     cameras were out
  6. write traffic.npz, nodes.csv, adjacency.csv, metadata.json
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from preprocessing.pneuma.prepare import check_raw, read_checksums
from preprocessing.pneuma.preprocess import free_flow_speed, load_config, load_network
from preprocessing.pneuma.quality import covered_bins, runs_of_true

from .assign import MI, assign_recording
from .prepare import CENTRAL, FT, interim_files, prepare_all


# ------------------------------------------------------------------ stage 4: camera gaps
def pass_profiles(pieces, length, cells):
    """Vehicle passes over each cell of every edge (edge e split into cells[e]
    equal cells): how often the cell was covered by a movement piece, i.e.
    flow x duration. Computed on a 1 m grid and averaged per cell. pieces: a
    movement-piece file or a dict with edge, a0, a1."""
    p = np.load(pieces) if isinstance(pieces, (str, Path)) else pieces
    edge = p["edge"].astype(np.int64)
    lower = np.minimum(p["a0"], p["a1"]).astype(np.float64)
    upper = np.maximum(p["a0"], p["a1"]).astype(np.float64)
    n1 = np.ceil(length).astype(np.int64) + 1
    offset = np.r_[0, np.cumsum(n1)]
    i0 = offset[edge] + np.clip(np.floor(lower), 0, n1[edge] - 1).astype(np.int64)
    i1 = offset[edge] + np.clip(np.floor(upper), 0, n1[edge] - 1).astype(np.int64)
    diff = np.zeros(offset[-1] + 1)
    np.add.at(diff, i0, 1.0)
    np.add.at(diff, i1, -1.0)
    passes = np.cumsum(diff)[:-1]
    profiles = []
    for e in range(len(length)):
        metres = passes[offset[e]:offset[e] + int(np.ceil(length[e]))]
        cell = np.minimum(((np.arange(len(metres)) + 0.5) / length[e] * cells[e]).astype(int), cells[e] - 1)
        profiles.append(np.bincount(cell, weights=metres, minlength=cells[e]) /
                        np.maximum(np.bincount(cell, minlength=cells[e]), 1))
    return profiles


def with_lane_traffic(pieces_path, edges, areas):
    """Movement pieces for camera-gap detection: the mainline's, plus ramp
    traffic in the acceleration / deceleration lanes (outside the ramp itself)
    moved onto the mainline segment at the same milepost. Camera gaps affect
    all lanes alike, and without the lane traffic the mainline would look
    like a gap where on-ramp vehicles have not merged yet."""
    p = np.load(pieces_path)
    edge, a0, a1 = p["edge"].astype(np.int64), p["a0"].astype(np.float64), p["a1"].astype(np.float64)
    start, end = edges.from_mi.values, edges.to_mi.values
    travel = np.sign(end - start)
    ramp_edges = edges[edges.highway.str.endswith("_ramp")]
    mm0, mm1 = start[edge] + travel[edge] * a0 / MI, start[edge] + travel[edge] * a1 / MI
    keep = ~np.isin(edge, ramp_edges.edge_id)
    new_edge = edge.copy()
    for _, r in ramp_edges.iterrows():
        area = areas.set_index("ramp").loc[r.ramp]
        lane = (edge == r.edge_id) & ((mm0 < area.ramp_from) | (mm0 > area.ramp_to))
        main = edges[edges.highway == f"{r.direction}_main"]
        lo, hi = np.minimum(main.from_mi, main.to_mi).values, np.maximum(main.from_mi, main.to_mi).values
        k = np.searchsorted(np.sort(lo), mm0[lane], side="right") - 1
        ids = main.edge_id.values[np.argsort(lo)]
        valid = (k >= 0) & (mm0[lane] <= np.sort(hi)[np.clip(k, 0, None)])
        idx = np.flatnonzero(lane)[valid]
        new_edge[idx] = ids[k[valid]]
        keep[idx] = True
    e = new_edge[keep]
    length = np.abs(end - start) * MI
    return {"edge": e, "a0": np.clip(np.abs(mm0[keep] - start[e]) * MI, 0, length[e]),
            "a1": np.clip(np.abs(mm1[keep] - start[e]) * MI, 0, length[e])}


def camera_gaps(profiles, edges, factor, areas=None):
    """Observed cells per edge: flow >= factor x the median of the edge's
    mainline section (between ramp junctions). Inside a ramp's designated area
    the flow changes by design (vehicles merge, diverge and leave the cameras'
    reach), so a ramp, and mainline cells within the milepost range of a ramp
    area of the same direction, count as observed."""
    observed = [None] * len(edges)
    for _, group in edges.groupby("section", sort=False):
        ids = group.edge_id.values
        values = np.concatenate([profiles[e] for e in ids])
        ramp = group.highway.str.endswith("_ramp").all()
        ok = np.ones(len(values), bool) if ramp else values >= factor * np.median(values)
        for e, part in zip(ids, np.split(ok, np.cumsum([len(profiles[e]) for e in ids])[:-1])):
            if areas is not None and not ramp:
                r = edges.loc[e]
                centre = r.from_mi + (np.arange(len(part)) + 0.5) / len(part) * (r.to_mi - r.from_mi)
                for _, a in areas[areas.kept & (areas.direction == r.direction)].iterrows():
                    part = part | ((centre >= a.area_from) & (centre <= a.area_to))
            observed[e] = part
    return observed


# ------------------------------------------------------------------ stage 5: aggregation
def aggregate_observed(pieces_path, observed, length, n_bins, bin_seconds):
    """Total time spent (TTS) and distance travelled (TTD) per (bin, edge),
    counting only movement inside the observed cells of each edge."""
    cells = np.array([len(o) for o in observed])
    cell_len = length / cells
    ok_all = np.concatenate(observed).astype(np.float64)
    cum_all = np.concatenate([np.r_[0.0, np.cumsum(o * cl)] for o, cl in zip(observed, cell_len)])
    off_ok, off_cum = np.r_[0, np.cumsum(cells)[:-1]], np.r_[0, np.cumsum(cells + 1)[:-1]]

    def covered_upto(e, s):
        idx = np.clip(np.floor(s / cell_len[e]), 0, cells[e] - 1).astype(np.int64)
        rest = np.clip(s - idx * cell_len[e], 0, cell_len[e])
        return cum_all[off_cum[e] + idx] + ok_all[off_ok[e] + idx] * rest

    p = np.load(pieces_path)
    edge, t0, t1 = p["edge"].astype(np.int64), p["t0"], p["t1"]
    dist, a0, a1 = p["dist"].astype(np.float64), p["a0"].astype(np.float64), p["a1"].astype(np.float64)
    lower, upper = np.minimum(a0, a1), np.maximum(a0, a1)
    span = upper - lower
    overlap = covered_upto(edge, upper) - covered_upto(edge, lower)
    at_point = ok_all[off_ok[edge] + np.clip(np.floor(a0 / cell_len[edge]), 0, cells[edge] - 1).astype(np.int64)]
    inside = np.where(span > 1e-6, overlap / np.where(span > 1e-6, span, 1), at_point)
    duration = t1 - t0
    b0 = np.floor(t0 / bin_seconds).astype(np.int64)
    b1 = np.floor(np.nextafter(t1, t0) / bin_seconds).astype(np.int64)
    assert np.all(b1 - b0 <= 1), "a movement piece spans more than two bins"
    first = np.where(b1 > b0, ((b0 + 1) * bin_seconds - t0) / np.where(duration > 0, duration, 1), 1.0)
    tts = np.zeros((n_bins, len(length)))
    ttd = np.zeros((n_bins, len(length)))
    for bins, share in ((b0, first), (b1, 1.0 - first)):
        ok = (bins < n_bins) & (share > 0) & (inside > 0)
        np.add.at(tts, (bins[ok], edge[ok]), duration[ok] * share[ok] * inside[ok])
        np.add.at(ttd, (bins[ok], edge[ok]), dist[ok] * share[ok] * inside[ok])
    return tts, ttd


def zone_coverage(npz_path, n_bins, bin_seconds, cov):
    """Bins where the cameras cover each direction: the mainline is split into
    zones; a bin is covered when every normally active zone (seen in >=
    active_share of minutes) holds a vehicle within +-window_s/2. Insensitive
    to traffic volume, unlike a cell-occupancy measure."""
    from scipy.ndimage import uniform_filter1d
    d = np.load(npz_path)
    x, lane = d["x_ft"] * FT, d["lane"]
    b = (d["time"] // bin_seconds).astype(np.int64)
    ok = (b < n_bins) & (np.abs(lane) == 1)
    covered = np.ones(n_bins, dtype=bool)
    half = int(round(cov["window_s"] / 2 / bin_seconds))
    per_minute_bins = int(round(60 / bin_seconds))
    for sgn in (-1, 1):
        m = ok & (np.sign(lane) == sgn)
        zone = ((x[m] - x[m].min()) // cov["zone_m"]).astype(np.int64)
        counts = np.zeros((n_bins, zone.max() + 1))
        np.add.at(counts, (b[m], zone), 1)
        n_min = n_bins // per_minute_bins
        per_minute = counts[:n_min * per_minute_bins].reshape(n_min, per_minute_bins, -1).sum(1) > 0
        active = per_minute.mean(0) >= cov["active_share"]
        windowed = uniform_filter1d(counts[:, active], size=2 * half + 1, axis=0, mode="constant")
        covered &= (windowed > 0).all(1)
    if not covered.any():
        return covered
    return covered_bins(covered.astype(float), 1.0, cov["margin_bins"], cov["min_piece_bins"])


def links_through_dropped(edges, length, selected):
    """Directed links between selected segments: i -> j when j follows i,
    directly or through segments that were dropped (e.g. a mainline segment
    with no observed length on some day), so the mainline stays connected.
    distance = midpoint to midpoint, including the dropped segments between."""
    position = {e: k for k, e in enumerate(np.flatnonzero(selected))}
    starting = {}
    for e, u in enumerate(edges.u.values):
        starting.setdefault(u, []).append(e)
    links = []
    for i in position:
        stack, seen = [(f, 0.0) for f in starting.get(edges.v.values[i], []) if f != i], set()
        while stack:
            f, between = stack.pop()
            if f in seen:
                continue
            seen.add(f)
            if selected[f]:
                links.append({"from": position[i], "to": position[f],
                              "distance": round(float((length[i] + length[f]) / 2 + between), 3)})
            else:
                stack += [(g, between + length[f]) for g in starting.get(edges.v.values[f], []) if g != f]
    return sorted(links, key=lambda link: (link["from"], link["to"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/i24/config.yaml")
    parser.add_argument("--skip-checksums", action="store_true",
                        help="only check that the raw files exist (hashing 55 GB takes a few minutes)")
    args = parser.parse_args()
    config = load_config(args.config)
    paths, sampling, gaps_cfg = config["paths"], config["sampling"], config["camera_gaps"]
    raw_dir, interim, out_dir = Path(paths["raw_dir"]), Path(paths["interim_dir"]), Path(paths["output_dir"])
    bin_s = sampling["bin_seconds"]
    workers = config["workers"]
    recordings = list(config["recordings"])

    print(f"1/6 checking {len(recordings)} raw files in {raw_dir}", flush=True)
    check_raw(raw_dir, read_checksums(paths["raw_checksums"]), verify_hash=not args.skip_checksums,
              workers=workers)
    print("2/6 downsampling to 1 Hz and 5 Hz", flush=True)
    prepare_all(raw_dir, interim, config["recordings"], sampling["ramp_zone_m"], workers=workers)

    print(f"3/6 assigning {sampling['matching_hz']} Hz samples to segments (ramps only in their areas)", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stats = dict(pool.map(assign_recording, recordings, [config] * len(recordings)))
    totals = {k: sum(s[k] for s in stats.values()) for k in
              ("fragments", "parked_fragments", "direction_label_differs", "samples_ramp", "samples_mainline")}
    excluded = sum(r["excluded_through_breaks"] for s in stats.values() for r in s["ramps"].values())
    print(f"  fragments: {totals['fragments']:,} ({totals['parked_fragments']:,} parked, "
          f"{totals['direction_label_differs']:,} with a direction label contradicting their side); "
          f"samples: {totals['samples_mainline']:,} mainline, {totals['samples_ramp']:,} ramp; "
          f"{excluded:,} lane fragments stitched to through vehicles")

    print("4/6 camera gaps per day", flush=True)
    edges, edges_metric = load_network(config)
    areas = pd.read_csv(paths["ramp_areas"])
    length = shapely.length(edges_metric.geometry.values)
    cells = np.maximum(1, np.round(length / gaps_cfg["cell_m"])).astype(int)
    observed, observed_length = {}, {}
    for name in recordings:
        profiles = pass_profiles(with_lane_traffic(interim / f"assigned_{name}.npz", edges, areas), length, cells)
        observed[name] = camera_gaps(profiles, edges, gaps_cfg["factor"], areas)
        observed_length[name] = np.array([o.mean() * L for o, L in zip(observed[name], length)])
    lengths_by_day = np.stack([observed_length[n] for n in recordings])
    print(f"  observed share of segment length: mean {lengths_by_day.sum() / (length.sum() * len(recordings)):.1%}")

    print(f"5/6 aggregation in {bin_s:g} s bins and time trimming", flush=True)
    per_day, boundaries, trimming, start = {}, [], {}, 0
    for name in recordings:
        npz_1hz, npz_5hz = interim_files(interim, name)
        n_bins = int(np.load(npz_5hz)["time"].max() // bin_s)
        tts, ttd = aggregate_observed(interim / f"assigned_{name}.npz", observed[name], length, n_bins, bin_s)
        keep = zone_coverage(npz_1hz, n_bins, bin_s, config["coverage"])
        trimming[name] = {"bins": n_bins, "kept_bins": int(keep.sum()),
                          "removed_seconds": float((n_bins - keep.sum()) * bin_s)}
        runs = runs_of_true(keep)
        per_day[name] = (tts, ttd, runs)
        for piece, (a, z) in enumerate(runs):
            boundaries.append({"recording": name, "piece": piece, "start": int(start), "end": int(start + z - a),
                               "t_start_s": float(a * bin_s), "t_end_s": float(z * bin_s)})
            start += z - a
    traffic_any = np.stack([sum(per_day[n][0][a:z].sum(0) for a, z in per_day[n][2]) for n in recordings])
    selected = (traffic_any > 0).all(0) & (lengths_by_day >= gaps_cfg["min_observed_m"]).all(0)
    nodes_idx = np.flatnonzero(selected)

    counts, flows, speeds, masks, tts_all = [], [], [], [], []
    for d, name in enumerate(recordings):
        tts, ttd, runs = per_day[name]
        L_obs = lengths_by_day[d, nodes_idx]
        for a, z in runs:
            s, t = tts[a:z][:, nodes_idx], ttd[a:z][:, nodes_idx]
            counts.append(s / bin_s * (length[nodes_idx] / L_obs))  # scaled to the full segment
            flows.append(t / (L_obs * bin_s) * 3600.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                speeds.append(np.where(s > 0, t / s * 3.6, np.nan))
            masks.append(s > 0)
            tts_all.append(s)
    count, flow, speed = np.concatenate(counts), np.concatenate(flows), np.concatenate(speeds)
    mask, tts_sel = np.concatenate(masks), np.concatenate(tts_all)
    highway = edges.highway.astype(str).values[nodes_idx]
    free_flow = free_flow_speed(tts_sel, speed, highway, config["free_flow"])
    traffic = np.stack([count, flow, speed], axis=-1).astype(np.float32)

    print("6/6 writing outputs", flush=True)
    adjacency = links_through_dropped(edges, length, selected)
    nodes = pd.DataFrame({
        "node_id": np.arange(len(nodes_idx)), "edge_id": nodes_idx,
        "name": edges["name"].astype(str).values[nodes_idx], "highway": highway,
        "direction": edges.direction.values[nodes_idx], "u": edges.u.values[nodes_idx],
        "v": edges.v.values[nodes_idx], "from_mi": edges.from_mi.values[nodes_idx],
        "to_mi": edges.to_mi.values[nodes_idx], "length_m": length[nodes_idx].round(2),
        "observed_length_min_m": lengths_by_day[:, nodes_idx].min(0).round(2),
        "observed_length_mean_m": lengths_by_day[:, nodes_idx].mean(0).round(2),
        "free_flow_kmh": free_flow.round(2),
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "traffic.npz", traffic=traffic, observed_mask=mask,
                        observed_length_m=lengths_by_day[:, nodes_idx].astype(np.float32))
    nodes.to_csv(out_dir / "nodes.csv", index=False)
    pd.DataFrame(adjacency, columns=["from", "to", "distance"]).to_csv(out_dir / "adjacency.csv", index=False)
    days = {}
    for name in recordings:
        t0 = float(np.load(interim_files(interim, name)[0])["t0_epoch"])
        days[name] = {"date": datetime.fromtimestamp(t0, CENTRAL).strftime("%Y-%m-%d"),
                      "time_origin": datetime.fromtimestamp(t0, CENTRAL).isoformat(timespec="milliseconds"),
                      "observed_length_share": round(float(lengths_by_day[recordings.index(name), nodes_idx].sum()
                                                           / length[nodes_idx].sum()), 4)}
    metadata = {
        "dataset": "I-24 MOTION (Nashville), road coordinates",
        "shape": list(traffic.shape),
        "features": ["average_vehicle_count", "flow_veh_per_h", "speed_kmh"],
        "count": "time-weighted vehicles on the observed part of the segment, scaled to its full length",
        "speed_fill": "none: speed is NaN where observed_mask is False (no vehicle on the observed part)",
        "observed_length_m": "traffic.npz key, (recording, node): observed length after camera gaps, per day",
        "free_flow_kmh": "nodes.csv reference only, not applied",
        "bin_seconds": bin_s, "sample_hz": sampling["matching_hz"],
        "recording_boundaries": boundaries, "recordings": days,
        "coverage_trim": trimming,
        "network": {"file": paths["network"], "edges_total": len(edges), "nodes_selected": int(len(nodes_idx))},
        "assignment_stats": {k: {kk: vv for kk, vv in v.items() if kk != "key"} for k, v in stats.items()},
        "ramp_areas": pd.read_csv(paths["ramp_areas"]).to_dict(orient="records"), "config": config,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float))
    removed = sum(v["removed_seconds"] for v in trimming.values())
    print(f"  tensor {traffic.shape} in {len(boundaries)} pieces ({removed:g} s trimmed); {len(nodes_idx)} of "
          f"{len(edges)} segments, {len(adjacency)} links; speed NaN {1 - mask.mean():.1%}")
    unselected = [edges["name"].values[e] for e in np.flatnonzero(~selected)]
    if unselected:
        print(f"  not selected: {unselected}")
    print(f"  wrote {out_dir}")


if __name__ == "__main__":
    main()
