"""inD location 2 -> per-segment average vehicle count, flow and speed in 1 s bins.

Run from the repository root:

    python -m preprocessing.ind.preprocess [--config preprocessing/ind/config.yaml]

The matching, aggregation and quality stages are the pNEUMA pipeline's
(preprocessing/pneuma); what differs for inD is one fixed camera over one
intersection. Stages (slow ones are cached under paths.interim_dir):
  1. check the raw recordings against raw_checksums.sha256
  2. downsample every recording to 1 Hz and 5 Hz
  3. quality: georeferencing drift check
  4. 5 Hz direction-checked map matching -> smoothed segment visits -> pieces
  5. observed stretch of every edge, all recordings pooled
  6. Edie aggregation in 1 s bins (whole recordings, no coverage trimming)
  7. write traffic.npz, nodes.csv, adjacency.csv, segments.geojson, metadata.json
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.ops import substring

from preprocessing.pneuma.geo_io import write_geojson
from preprocessing.pneuma.prepare import check_raw, interim_path, read_checksums
from preprocessing.pneuma.preprocess import (aggregate, free_flow_speed, load_config, load_network,
                                             match_recording)
from preprocessing.pneuma.quality import drift_check

from .prepare import prepare_all, recording_ids, recording_meta, recording_name


# ------------------------------------------------------------------ stage 5: observed stretch
def observed_intervals_pooled(interim, kept, length, clipping):
    """[lo, hi] metres along every edge seen by the camera: the quantiles of
    moving positions along the edge with all kept recordings pooled, snapped to
    an end when within max(snap_m, snap_fraction x length). NaN when an edge has
    fewer than min_samples moving pieces."""
    n = len(length)
    snap = np.maximum(clipping["snap_m"], clipping["snap_fraction"] * length)
    moving_ms = clipping["moving_kmh"] / 3.6
    edges, positions = [], []
    for name in kept:
        p = np.load(Path(interim) / f"pieces_{name}.npz")
        duration = p["t1"] - p["t0"]
        moving = (duration > 0) & (np.abs(p["dist"]) / np.where(duration > 0, duration, 1) > moving_ms)
        edges.append(p["edge"][moving])
        positions.append(((p["a0"] + p["a1"]) / 2)[moving])
    frame = pd.DataFrame({"edge": np.concatenate(edges), "pos": np.concatenate(positions)})
    g = frame.groupby("edge").pos
    q_lo, q_hi = clipping["quantiles"]
    stats = pd.DataFrame({"n": g.size(), "lo": g.quantile(q_lo), "hi": g.quantile(q_hi)}).reindex(range(n))
    ok = (stats.n >= clipping["min_samples"]).values
    lo = np.where(ok, np.where(stats.lo.values < snap, 0.0, stats.lo.values), np.nan)
    hi = np.where(ok, np.where(stats.hi.values > length - snap, length, stats.hi.values), np.nan)
    return lo, hi


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/ind/config.yaml")
    parser.add_argument("--skip-checksums", action="store_true",
                        help="only check that the raw files exist")
    args = parser.parse_args()
    config = load_config(args.config)
    paths, sampling = config["paths"], config["sampling"]
    raw_dir, interim, out_dir = Path(paths["raw_dir"]), Path(paths["interim_dir"]), Path(paths["output_dir"])
    bin_s = sampling["bin_seconds"]
    workers = config["workers"]

    checksums = read_checksums(paths["raw_checksums"])
    ids = recording_ids(checksums)
    recordings = [recording_name(rid) for rid in ids]
    print(f"1/7 checking {len(checksums)} raw files ({len(ids)} recordings) in {raw_dir}", flush=True)
    check_raw(raw_dir, checksums, verify_hash=not args.skip_checksums, workers=workers)
    meta = {recording_name(rid): recording_meta(raw_dir, rid) for rid in ids}
    wrong = [n for n, m in meta.items() if int(m.locationId) != config["recordings"]["location_id"]]
    if wrong:
        raise ValueError(f"recordings not at location {config['recordings']['location_id']}: {wrong}")

    print("2/7 downsampling to 1 Hz and 5 Hz", flush=True)
    prepare_all(raw_dir, interim, ids, workers=workers)

    print("3/7 drift check", flush=True)
    interim_file = lambda name, hz: interim_path(interim, name, hz)
    edges, edges_metric = load_network(config)
    drift = drift_check(interim_file, recordings, edges_metric, config["area"]["metric_crs"],
                        **{k: config["drift_check"][k] for k in
                           ("orphan_share", "on_road_share", "on_road_m")},
                        cell=config["drift_check"]["cell_m"],
                        moving_kmh=config["drift_check"]["moving_kmh"])
    print(drift.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    excluded = {name: "drone misalignment (drift check)" for name in drift.recording[drift.drifted]}
    excluded.update({n: r for n, r in (config["recordings"]["exclude"] or {}).items() if n in recordings})
    kept = [name for name in recordings if name not in excluded]
    print(f"  kept {len(kept)}, excluded {sorted(excluded)}")

    print(f"4/7 map matching {len(kept)} recordings at {sampling['matching_hz']} Hz", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stats = dict(pool.map(match_recording, kept, [recordings.index(n) for n in kept],
                              [config] * len(kept)))
    print(f"  vehicle tracks: {sum(s['tracks'] for s in stats.values()):,} "
          f"(+{sum(s.get('parked_tracks', 0) for s in stats.values()):,} parked, dropped)")

    print("5/7 observed stretch per edge (recordings pooled)", flush=True)
    length = shapely.length(edges_metric.geometry.values)
    n_edges = len(edges)
    lo, hi = observed_intervals_pooled(interim, kept, length, config["clipping"])
    observed_length = np.where(np.isfinite(lo) & np.isfinite(hi), np.clip(hi - lo, 0, None), 0.0)

    print(f"6/7 aggregation in {bin_s:g} s bins", flush=True)
    tts_parts, ttd_parts, boundaries = [], [], []
    start = 0
    for name in kept:
        # from the data, not the cached stats, which keep the bin size of the run that wrote them
        n_bins = int(np.load(interim_file(name, sampling["matching_hz"]))["time"].max() // bin_s)
        tts, ttd = aggregate(interim, name, np.nan_to_num(lo), np.nan_to_num(hi), n_bins, n_edges, bin_s)
        boundaries.append({"recording": name, "piece": 0, "start": start, "end": start + n_bins,
                           "t_start_s": 0.0, "t_end_s": float(n_bins * bin_s)})
        start += n_bins
        tts_parts.append(tts)
        ttd_parts.append(ttd)
    tts, ttd = np.concatenate(tts_parts), np.concatenate(ttd_parts)
    per_recording = np.stack([tts[b["start"]:b["end"]].sum(0) for b in boundaries])
    selected = (per_recording > 0).all(0) & (observed_length >= config["clipping"]["min_observed_m"])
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
    # a link i -> j needs both ends inside the camera view: i observed up to its
    # end node and j from its start node (all links pass through the junction);
    # no U-turns, i.e. no link from an inbound arm to its own outbound arm
    position = {e: k for k, e in enumerate(nodes_idx)}
    reaches_end = np.isclose(hi, length, atol=0.01)
    starts_at_start = np.isclose(lo, 0.0, atol=0.01)
    u, v = edges.u.values, edges.v.values
    adjacency = [{"from": position[i], "to": position[j],
                  "distance": round(float((length[i] + length[j]) / 2), 3)}
                 for i in nodes_idx for j in nodes_idx
                 if i != j and v[i] == u[j] and reaches_end[i] and starts_at_start[j]
                 and not (u[i] == v[j] and v[i] == u[j])]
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
        "osm_edge_id": edges.osm_edge_id.values[nodes_idx],
        "osm_u": edges.u.values[nodes_idx], "osm_v": edges.v.values[nodes_idx],
        "name": edges["name"].astype(str).values[nodes_idx], "highway": highway,
        "length_m": length[nodes_idx].round(2),
        "observed_from_m": lo[nodes_idx].round(2), "observed_to_m": hi[nodes_idx].round(2),
        "observed_length_m": L.round(2), "clipped": L < length[nodes_idx] - 0.01,
        "free_flow_kmh": free_flow.round(2),
        "lat": [m[0] for m in mid], "lon": [m[1] for m in mid],
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "traffic.npz", traffic=traffic, observed_mask=mask)
    nodes.to_csv(out_dir / "nodes.csv", index=False)
    pd.DataFrame(adjacency, columns=["from", "to", "distance"]).to_csv(out_dir / "adjacency.csv", index=False)
    write_geojson(gpd.GeoDataFrame(
        nodes[["node_id", "edge_id", "name", "highway", "observed_from_m", "observed_to_m",
               "observed_length_m", "clipped"]],
        geometry=stretches, crs=config["area"]["metric_crs"]), out_dir / "segments.geojson", "segments")
    metadata = {
        "dataset": "inD location 2 (Aachen, Bismarckstraße / Schlossstraße / Rehmannstraße)",
        "shape": list(traffic.shape),
        "features": ["average_vehicle_count", "flow_veh_per_h", "speed_kmh"],
        "speed_fill": "none: speed is NaN where observed_mask is False (no vehicle on the segment)",
        "free_flow_kmh": "nodes.csv reference only, not applied",
        "bin_seconds": bin_s, "sample_hz": sampling["matching_hz"],
        "recording_boundaries": boundaries,
        "recordings": {name: {"recording_id": int(m.recordingId), "weekday": str(m.weekday),
                              "start_hour": int(m.startTime), "duration_s": float(m.duration)}
                       for name, m in meta.items() if name in kept},
        "excluded_recordings": excluded,
        "excluded_vehicle_types": sorted(sampling["exclude_types"]),
        "network": {"file": paths["network"], "edges_total": n_edges,
                    "nodes_selected": int(len(nodes_idx))},
        "config": config,
        "drift_check": drift.to_dict(orient="records"),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float))

    print(f"  tensor {traffic.shape} in {len(boundaries)} recordings; {len(nodes_idx)} segments "
          f"({nodes.clipped.sum()} clipped), {len(adjacency)} links; speed NaN {1 - mask.mean():.1%}")
    print(f"  wrote {out_dir}")


if __name__ == "__main__":
    main()
