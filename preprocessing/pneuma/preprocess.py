"""pNEUMA -> per-segment average vehicle count, flow and speed in 5 s bins.

Run from the repository root:

    python -m preprocessing.pneuma.preprocess [--config preprocessing/pneuma/config.yaml]

Stages (slow ones are cached under paths.interim_dir):
  1. check the raw recordings against raw_checksums.sha256
  2. downsample every recording to 1 Hz and 5 Hz
  3. quality: study-area extent and georeferencing drift check
  4. 5 Hz direction-checked map matching -> smoothed segment visits -> pieces
  5. observed stretch of every edge (clipping to the drone footprint)
  6. Edie aggregation in 5 s bins, trimmed to full drone coverage; segment
     selection and links
  7. write traffic.npz, nodes.csv, adjacency.csv, segments.geojson, metadata.json
"""
import argparse
import json
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import yaml
from pyproj import Transformer
from shapely.ops import substring

from .geo_io import write_geojson
from .prepare import check_raw, interim_path, prepare_all, read_checksums
from .quality import coverage, covered_bins, drift_check, extent_check, runs_of_true
from .segments import UNMATCHED, Network, headings, match, track_visits

TRACK_OFFSET = 100_000  # track ids are made unique across recordings: id + offset * index


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_network(config):
    edges = gpd.read_file(config["paths"]["network"])
    return edges, edges.to_crs(config["area"]["metric_crs"])


# ------------------------------------------------------------------ stage 4: matching
def match_lane_groups(points, heading, network, highway, lane, config):
    """Like segments.match, but a sample may only match edges whose highway
    class its lane allows: config["lane_groups"] = [{lanes: [...], highway: [...]}].
    Used where the data has lane ids (NGSIM); pNEUMA has none."""
    matching = config["matching"]
    labels = np.full(len(points), UNMATCHED, dtype=np.int64)
    for rule in config["lane_groups"]:
        allowed = np.flatnonzero(np.isin(highway, rule["highway"]))
        sub = Network(network.geoms[allowed], network.length[allowed], network.u[allowed],
                      network.v[allowed], network.graph)
        rows = np.flatnonzero(np.isin(lane, rule["lanes"]))
        local = match(points[rows], heading[rows], sub, shapely.STRtree(sub.geoms),
                      matching["max_distance_m"], matching["heading_tolerance_deg"])
        labels[rows] = np.where(local >= 0, allowed[np.maximum(local, 0)], UNMATCHED)
    return labels


def match_recording(name, index, config):
    """Matched movement pieces and visits for one recording (cached)."""
    interim = Path(config["paths"]["interim_dir"])
    out = interim / f"pieces_{name}.npz"
    stats_path = interim / f"stats_{name}.json"
    if out.exists() and stats_path.exists():
        return name, json.loads(stats_path.read_text())
    sampling, matching = config["sampling"], config["matching"]
    hz = sampling["matching_hz"]
    edges, edges_metric = load_network(config)
    network = Network.from_edges(edges_metric)
    tree = shapely.STRtree(network.geoms)
    to_metric = Transformer.from_crs(4326, config["area"]["metric_crs"], always_xy=True)

    d = np.load(interim_path(interim, name, hz))
    keep = ~np.isin(d["type_names"][d["type"]], sampling["exclude_types"])
    x, y = to_metric.transform(d["lon"][keep], d["lat"][keep])
    track = d["track"][keep].astype(np.int64) + TRACK_OFFSET * index
    time = d["time"][keep]
    points = shapely.points(x, y)
    heading = headings(x, y, track, round(matching["heading_window_s"] * hz))
    if config.get("lane_groups"):
        labels = match_lane_groups(points, heading, network, edges.highway.astype(str).values,
                                   d["lane"][keep], config)
    else:
        labels = match(points, heading, network, tree, matching["max_distance_m"],
                       matching["heading_tolerance_deg"])
    stats, pieces, visits = Counter(), [], []
    bounds = np.r_[0, np.flatnonzero(np.diff(track)) + 1, len(track)]
    for s, e in zip(bounds[:-1], bounds[1:]):
        if np.hypot(x[s:e] - x[s], y[s:e] - y[s]).max() < sampling["parked_max_displacement_m"]:
            stats["parked_tracks"] += 1
            continue
        stats["tracks"] += 1
        visits += track_visits(track[s], labels[s:e], time[s:e], points[s:e], network,
                               min_dwell=round(matching["glitch_window_s"] * hz),
                               bridge_factor=matching["bridge_factor"],
                               bridge_slack=matching["bridge_slack_m"], stats=stats,
                               max_relabel=round(matching["intersection_relabel_s"] * hz),
                               pieces=pieces)
    columns = [np.concatenate([p[k] for p in pieces]) for k in range(6)]
    np.savez_compressed(out, edge=columns[0].astype(np.int32), t0=columns[1], t1=columns[2],
                        dist=columns[3].astype(np.float32), a0=columns[4].astype(np.float32),
                        a1=columns[5].astype(np.float32))
    pd.DataFrame(visits).to_pickle(interim / f"visits_{name}.pkl")
    stats["bins"] = int(d["time"].max() // sampling["bin_seconds"])
    stats_path.write_text(json.dumps(stats))
    return name, dict(stats)


# ------------------------------------------------------------------ stage 5: observed stretch
def observed_intervals(interim, kept, length, clipping):
    """[lo, hi] metres along every edge that the drones observe in every kept
    recording: per recording the 1st-99th percentile of moving positions,
    snapped to an end when within max(snap_m, snap_fraction x length)."""
    n = len(length)
    snap = np.maximum(clipping["snap_m"], clipping["snap_fraction"] * length)
    moving_ms = clipping["moving_kmh"] / 3.6
    q_lo, q_hi = clipping["quantiles"]
    lo_all, hi_all = [], []
    for name in kept:
        p = np.load(Path(interim) / f"pieces_{name}.npz")
        duration = p["t1"] - p["t0"]
        moving = (duration > 0) & (np.abs(p["dist"]) / np.where(duration > 0, duration, 1) > moving_ms)
        frame = pd.DataFrame({"edge": p["edge"][moving], "pos": ((p["a0"] + p["a1"]) / 2)[moving]})
        g = frame.groupby("edge").pos
        stats = pd.DataFrame({"n": g.size(), "lo": g.quantile(q_lo), "hi": g.quantile(q_hi)}) \
                  .reindex(range(n))
        ok = (stats.n >= clipping["min_samples"]).values
        lo = np.where(stats.lo.values < snap, 0.0, stats.lo.values)
        hi = np.where(stats.hi.values > length - snap, length, stats.hi.values)
        lo_all.append(np.where(ok, lo, np.nan))
        hi_all.append(np.where(ok, hi, np.nan))
    lo_all, hi_all = np.array(lo_all), np.array(hi_all)
    with warnings.catch_warnings():  # edges never observed give all-NaN columns
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.nanmax(lo_all, axis=0)
        hi = np.nanmin(hi_all, axis=0)
        spread = np.nanmax(hi_all, axis=0) - np.nanmin(hi_all, axis=0)
    return lo, hi, spread


# ------------------------------------------------------------------ stage 6: aggregation
def aggregate(interim, name, lo, hi, n_bins, n_edges, bin_seconds):
    """Total time spent (TTS) and distance travelled (TTD) per (bin, edge),
    counting only movement inside each edge's observed stretch [lo, hi]."""
    p = np.load(Path(interim) / f"pieces_{name}.npz")
    edge, t0, t1 = p["edge"].astype(np.int64), p["t0"], p["t1"]
    dist, a0, a1 = p["dist"].astype(np.float64), p["a0"].astype(np.float64), p["a1"].astype(np.float64)
    lower, upper = np.minimum(a0, a1), np.maximum(a0, a1)
    span = upper - lower
    overlap = np.clip(np.minimum(upper, hi[edge]) - np.maximum(lower, lo[edge]), 0, None)
    point_inside = (a0 >= lo[edge]) & (a0 <= hi[edge])
    inside = np.where(span > 1e-6, overlap / np.where(span > 1e-6, span, 1), point_inside.astype(float))
    inside = np.nan_to_num(inside)
    duration = t1 - t0
    b0 = np.floor(t0 / bin_seconds).astype(np.int64)
    b1 = np.floor(np.nextafter(t1, t0) / bin_seconds).astype(np.int64)
    assert np.all(b1 - b0 <= 1), "a movement piece spans more than two bins"
    first = np.where(b1 > b0, ((b0 + 1) * bin_seconds - t0) / np.where(duration > 0, duration, 1), 1.0)
    tts = np.zeros((n_bins, n_edges))
    ttd = np.zeros((n_bins, n_edges))
    for bins, share in ((b0, first), (b1, 1.0 - first)):
        ok = (bins < n_bins) & (share > 0) & (inside > 0)
        np.add.at(tts, (bins[ok], edge[ok]), duration[ok] * share[ok] * inside[ok])
        np.add.at(ttd, (bins[ok], edge[ok]), dist[ok] * share[ok] * inside[ok])
    return tts, ttd


def free_flow_speed(tts, speed, highway, settings):
    """Per-edge reference free-flow speed (not applied to the data)."""
    reliable = np.where(tts >= settings["min_vehicle_seconds"], speed, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        free_flow = np.nanpercentile(reliable, settings["percentile"], axis=0)
    enough = (~np.isnan(reliable)).sum(0) >= settings["min_bins"]
    for cls in np.unique(highway):
        group = highway == cls
        fallback = (np.nanmedian(free_flow[group & enough]) if (group & enough).any()
                    else np.nanmedian(free_flow[enough]))
        free_flow[group & ~enough] = fallback
    return free_flow


def segment_links(interim, kept, selected, u, v, length, min_vehicles):
    """Directed links between selected edges from the matched trips: i -> j
    when at least min_vehicles vehicles leave i and next reach j, directly or
    across unselected edges (intersection connectors shorter than
    min_observed_m, streets clipped by the footprint). Never U-turns (j the
    reverse of i). Returns (i, j, distance): half of each edge plus the most
    common connecting path."""
    counts, paths = Counter(), defaultdict(Counter)
    for name in kept:
        visits = pd.read_pickle(interim / f"visits_{name}.pkl")
        visits = visits.sort_values(["track", "t_in"], kind="stable")
        for _, trip in visits.groupby("track", sort=False):
            last, path = None, []
            for e, entry in zip(trip.edge.values, trip.entry.values):
                if entry != "boundary":  # the trip restarts: nothing links across
                    last, path = None, []
                if selected[e]:
                    if last is not None and last != e:
                        counts[(last, e)] += 1
                        paths[(last, e)][tuple(path)] += 1
                    last, path = e, []
                elif last is not None:
                    path.append(e)
    return [(i, j, (length[i] + length[j]) / 2 + sum(length[e] for e in paths[(i, j)].most_common(1)[0][0]))
            for (i, j), n in sorted(counts.items())
            if n >= min_vehicles and not (u[i] == v[j] and v[i] == u[j])]


def largest_component(nodes, links):
    """The nodes of the largest weakly connected component of the link graph."""
    neighbours = defaultdict(set)
    for i, j, _ in links:
        neighbours[i].add(j)
        neighbours[j].add(i)
    unseen, best = set(nodes), set()
    while unseen:
        component, stack = set(), [unseen.pop()]
        while stack:
            node = stack.pop()
            component.add(node)
            stack += list(neighbours[node] & unseen)
            unseen -= neighbours[node]
        best = max(best, component, key=len)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/pneuma/config.yaml")
    parser.add_argument("--skip-checksums", action="store_true",
                        help="only check that the raw files exist (hashing 37 GB takes ~2 min)")
    args = parser.parse_args()
    config = load_config(args.config)
    paths, sampling = config["paths"], config["sampling"]
    raw_dir, interim, out_dir = Path(paths["raw_dir"]), Path(paths["interim_dir"]), Path(paths["output_dir"])
    bin_s = sampling["bin_seconds"]
    workers = config["workers"]

    checksums = read_checksums(paths["raw_checksums"])
    recordings = sorted(Path(name).stem for name in checksums)
    print(f"1/7 checking {len(recordings)} raw recordings in {raw_dir}", flush=True)
    check_raw(raw_dir, checksums, verify_hash=not args.skip_checksums, workers=workers)

    print("2/7 downsampling to 1 Hz and 5 Hz", flush=True)
    prepare_all(raw_dir, interim, recordings, workers=workers)

    print("3/7 quality checks", flush=True)
    interim_file = lambda name, hz: interim_path(interim, name, hz)
    outside = extent_check(interim_file, recordings, config["area"]["bbox"])
    print(f"  max share of points outside the bbox: {max(outside.values()):.5f}")
    edges, edges_metric = load_network(config)
    drift = drift_check(interim_file, recordings, edges_metric, config["area"]["metric_crs"],
                        **{k: config["drift_check"][k] for k in
                           ("orphan_share", "on_road_share", "on_road_m")},
                        cell=config["drift_check"]["cell_m"],
                        moving_kmh=config["drift_check"]["moving_kmh"])
    print(drift.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    excluded = {name: "drone misalignment (drift check)" for name in drift.recording[drift.drifted]}
    excluded.update({n: r for n, r in config["recordings"]["exclude"].items() if n in recordings})
    unexpected = set(drift.recording[drift.drifted]) - set(config["recordings"]["exclude"])
    if unexpected:
        print(f"  WARNING: drift check flags recordings not in config: {sorted(unexpected)}")
    kept = [name for name in recordings if name not in excluded]
    print(f"  kept {len(kept)}, excluded {sorted(excluded)}")

    print(f"4/7 map matching {len(kept)} recordings at {sampling['matching_hz']} Hz", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stats = dict(pool.map(match_recording, kept, [recordings.index(n) for n in kept],
                              [config] * len(kept)))
    print(f"  vehicle tracks: {sum(s['tracks'] for s in stats.values()):,}")

    print("5/7 observed stretch per edge", flush=True)
    length = shapely.length(edges_metric.geometry.values)
    n_edges = len(edges)
    lo, hi, spread = observed_intervals(interim, kept, length, config["clipping"])
    observed_length = np.where(np.isfinite(lo) & np.isfinite(hi), np.clip(hi - lo, 0, None), 0.0)

    print("6/7 aggregation and coverage trimming", flush=True)
    cov_cfg = config["coverage"]
    tts_parts, ttd_parts, boundaries, trimming = [], [], [], {}
    for name in kept:
        # from the data, not the cached stats, which keep the bin size of the run that wrote them
        n_bins = int(np.load(interim_file(name, sampling["matching_hz"]))["time"].max() // bin_s)
        tts, ttd = aggregate(interim, name, np.nan_to_num(lo), np.nan_to_num(hi), n_bins,
                             n_edges, bin_s)
        cov, _ = coverage(interim_file(name, 1), n_bins, config["area"]["bbox"][:2],
                          config["area"]["metric_crs"], cov_cfg["cell_m"], bin_s,
                          cov_cfg["active_share"])
        keep = covered_bins(cov, cov_cfg["factor"], cov_cfg["margin_bins"], cov_cfg["min_piece_bins"])
        trimming[name] = {"bins": n_bins, "kept_bins": int(keep.sum()),
                          "removed_seconds": float((n_bins - keep.sum()) * bin_s)}
        for piece, (a, z) in enumerate(runs_of_true(keep)):
            start = sum(t.shape[0] for t in tts_parts)
            boundaries.append({"recording": name, "piece": piece, "start": int(start),
                               "end": int(start + z - a), "t_start_s": float(a * bin_s),
                               "t_end_s": float(z * bin_s)})
            tts_parts.append(tts[a:z])
            ttd_parts.append(ttd[a:z])
    tts, ttd = np.concatenate(tts_parts), np.concatenate(ttd_parts)
    per_recording = np.stack([
        sum(tts[b["start"]:b["end"]].sum(0) for b in boundaries if b["recording"] == name)
        for name in kept])
    selected = (per_recording > 0).all(0) & (observed_length >= config["clipping"]["min_observed_m"])
    u, v = edges.u.values, edges.v.values
    links = segment_links(interim, kept, selected, u, v, length, config["links"]["min_vehicles"])
    if config["links"]["largest_component_only"]:
        main_network = largest_component(np.flatnonzero(selected), links)
        detached = sorted(set(np.flatnonzero(selected)) - main_network)
        print(f"  dropping {len(detached)} segment(s) not connected to the main network")
        selected[detached] = False
        links = [link for link in links if link[0] in main_network and link[1] in main_network]
    nodes_idx = np.flatnonzero(selected)

    L = observed_length[nodes_idx]
    count = tts[:, nodes_idx] / bin_s
    flow = ttd[:, nodes_idx] / (L * bin_s) * 3600.0
    with np.errstate(invalid="ignore", divide="ignore"):
        speed = np.where(tts[:, nodes_idx] > 0, ttd[:, nodes_idx] / tts[:, nodes_idx] * 3.6, np.nan)
    mask = tts[:, nodes_idx] > 0
    highway = edges.highway.astype(str).values[nodes_idx]
    free_flow = free_flow_speed(tts[:, nodes_idx], speed, highway, config["free_flow"])
    traffic = np.stack([count, flow, speed], axis=-1).astype(np.float32)

    print("7/7 writing outputs", flush=True)
    position = {e: k for k, e in enumerate(nodes_idx)}
    adjacency = [{"from": position[i], "to": position[j], "distance": round(float(d), 3)}
                 for i, j, d in links]
    to_lonlat = Transformer.from_crs(config["area"]["metric_crs"], 4326, always_xy=True)
    mid, stretches = [], []
    for e in nodes_idx:
        geom = edges_metric.geometry.values[e]
        point = shapely.line_interpolate_point(geom, (lo[e] + hi[e]) / 2)
        lon, lat = to_lonlat.transform(point.x, point.y)
        mid.append((lat, lon))
        stretches.append(substring(geom, lo[e], hi[e]))
    nodes = pd.DataFrame({
        "node_id": np.arange(len(nodes_idx)), "edge_id": nodes_idx,
        "osm_u": edges.u.values[nodes_idx], "osm_v": edges.v.values[nodes_idx],
        "osm_key": edges.key.values[nodes_idx], "name": edges["name"].astype(str).values[nodes_idx],
        "highway": highway, "length_m": length[nodes_idx].round(2),
        "observed_from_m": lo[nodes_idx].round(2), "observed_to_m": hi[nodes_idx].round(2),
        "observed_length_m": L.round(2), "clipped": L < length[nodes_idx] - 0.01,
        "free_flow_kmh": free_flow.round(2),
        "lat": [m[0] for m in mid], "lon": [m[1] for m in mid],
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "traffic.npz", traffic=traffic, observed_mask=mask)
    nodes.to_csv(out_dir / "nodes.csv", index=False)
    pd.DataFrame(adjacency).to_csv(out_dir / "adjacency.csv", index=False)
    write_geojson(gpd.GeoDataFrame(
        nodes[["node_id", "edge_id", "name", "highway", "observed_from_m", "observed_to_m",
               "observed_length_m", "clipped"]],
        geometry=stretches, crs=config["area"]["metric_crs"]), out_dir / "segments.geojson", "segments")
    metadata = {
        "dataset": "pNEUMA (Athens), dX merged drones",
        "shape": list(traffic.shape),
        "features": ["average_vehicle_count", "flow_veh_per_h", "speed_kmh"],
        "speed_fill": "none: speed is NaN where observed_mask is False (no vehicle on the edge)",
        "free_flow_kmh": "nodes.csv reference only, not applied",
        "bin_seconds": bin_s, "sample_hz": sampling["matching_hz"],
        "recording_boundaries": boundaries,
        "coverage_trim": {"per_recording": trimming, **cov_cfg},
        "excluded_recordings": excluded,
        "excluded_vehicle_types": sorted(sampling["exclude_types"]),
        "network": {"file": paths["network"], "edges_total": n_edges,
                    "nodes_selected": int(len(nodes_idx))},
        "config": config,
        "drift_check": drift.to_dict(orient="records"),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float))

    clipped = nodes.clipped.values
    print(f"  tensor {traffic.shape} in {len(boundaries)} pieces; {len(nodes_idx)} segments "
          f"({clipped.sum()} clipped), {len(adjacency)} links; speed NaN {1 - mask.mean():.1%}")
    print(f"  wrote {out_dir}")


if __name__ == "__main__":
    main()
