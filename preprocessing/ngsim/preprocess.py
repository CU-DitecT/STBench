"""NGSIM US-101 -> per-segment average vehicle count, flow and speed in 1.5 s bins.

Run from the repository root:

    python -m preprocessing.ngsim.preprocess [--config preprocessing/ngsim/config.yaml]

The matching and aggregation stages are the pNEUMA pipeline's
(preprocessing/pneuma), with matching restricted by NGSIM's lane ids. Stages
(slow ones are cached under paths.interim_dir):
  1. load the US-101 rows and check their content digest
  2. downsample to 1 Hz and 5 Hz
  3. 5 Hz lane-constrained, direction-checked map matching -> segment visits
  4. observed stretch of every segment, tightened where the camera picks up
     or loses vehicles
  5. Edie aggregation in 1.5 s bins, trimmed while the section fills and empties
  6. write traffic.npz, nodes.csv, adjacency.csv, segments.geojson, metadata.json
"""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.ops import substring

from preprocessing.pneuma.geo_io import write_geojson
from preprocessing.pneuma.preprocess import (aggregate, free_flow_speed, load_config, load_network,
                                             match_recording, observed_intervals)
from preprocessing.pneuma.quality import coverage, covered_bins, runs_of_true

from .prepare import RECORDING, content_digest, downsample, interim_files, load


# ------------------------------------------------------------------ stage 4: observed stretch
def camera_edge_clip(interim, name, lo, hi, clipping):
    """Tighten the observed stretch of edges where the camera picks up or loses
    most vehicles (at least half of the edge's visits start / end on it): start
    it where quantile q of those tracks have appeared and end it where 1 - q
    have not yet disappeared, so (nearly) every vehicle passing covers it all."""
    q = clipping["camera_edge_quantile"]
    visits = pd.read_pickle(Path(interim) / f"visits_{name}.pkl")
    lo, hi = lo.copy(), hi.copy()
    for edge, v in visits.groupby("edge"):
        starts, ends = v.along_in[v.entry == "start"], v.along_out[v.exit == "end"]
        if len(starts) >= clipping["min_samples"] and len(starts) >= 0.5 * len(v):
            lo[edge] = max(lo[edge], float(starts.quantile(q)))
        if len(ends) >= clipping["min_samples"] and len(ends) >= 0.5 * len(v):
            hi[edge] = min(hi[edge], float(ends.quantile(1 - q)))
    return lo, hi


# ------------------------------------------------------------------ stage 5: coverage trim
def covered(npz_path, n_bins, bin_s, cov):
    """Bins to keep. Coverage (share of normally active 40 m cells holding a
    tracked vehicle, from 1 Hz samples) is judged in fixed windows: in short
    bins the 1 Hz samples are too sparse and coverage flickers. A bin is kept
    when the windows holding its start and its end are both kept."""
    w = cov["window_s"]
    n_windows = int(np.ceil(n_bins * bin_s / w))
    share, _ = coverage(npz_path, n_windows, cov["origin"], cov["metric_crs"], cov["cell_m"], w,
                        cov["active_share"])
    keep = covered_bins(share, cov["factor"], cov["margin_windows"], cov["min_piece_windows"])
    first = (np.arange(n_bins) * bin_s // w).astype(int)
    last = np.minimum((np.nextafter((np.arange(n_bins) + 1) * bin_s, 0) // w).astype(int), n_windows - 1)
    return keep[first] & keep[last]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/ngsim/config.yaml")
    parser.add_argument("--skip-checksums", action="store_true",
                        help="skip the raw content check (the raw file is still read if no cache exists)")
    args = parser.parse_args()
    config = load_config(args.config)
    paths, sampling = config["paths"], config["sampling"]
    interim, out_dir = Path(paths["interim_dir"]), Path(paths["output_dir"])
    bin_s = sampling["bin_seconds"]
    name = RECORDING

    cached = all(p.exists() for p in interim_files(interim))
    if not (args.skip_checksums and cached):
        print(f"1/6 loading US-101 rows from {paths['raw_file']}", flush=True)
        frame, rows = load(paths["raw_file"])
        expected = json.loads(Path(paths["raw_content"]).read_text())
        if not args.skip_checksums:
            actual = {"rows_us101": rows, "rows": len(frame), "content_sha256": content_digest(frame)}
            wrong = [k for k in actual if actual[k] != expected[k]]
            if wrong:
                raise ValueError(f"raw NGSIM data differ from the reference in {wrong}: {actual}")
        print(f"  {rows:,} rows, {rows - len(frame):,} exact duplicates dropped", flush=True)
        print("2/6 downsampling to 1 Hz and 5 Hz", flush=True)
        print("  " + (downsample(frame, interim) if not cached else f"{name}: cached"), flush=True)
        del frame
    else:
        print("1-2/6 raw check skipped, downsampled tracks cached", flush=True)

    print(f"3/6 lane-constrained map matching at {sampling['matching_hz']} Hz", flush=True)
    _, stats = match_recording(name, 0, config)
    print(f"  vehicle tracks: {stats['tracks']:,}; transitions: {stats.get('direct', 0):,} direct, "
          f"{stats.get('bridged', 0):,} bridged, {stats.get('jump', 0):,} jumps")

    print("4/6 observed stretch per segment", flush=True)
    edges, edges_metric = load_network(config)
    length = shapely.length(edges_metric.geometry.values)
    n_edges = len(edges)
    lo, hi, _ = observed_intervals(interim, [name], length, config["clipping"])
    lo, hi = camera_edge_clip(interim, name, lo, hi, config["clipping"])
    observed_length = np.where(np.isfinite(lo) & np.isfinite(hi), np.clip(hi - lo, 0, None), 0.0)

    print(f"5/6 aggregation in {bin_s:g} s bins and coverage trim", flush=True)
    npz_5hz, npz_1hz = interim_files(interim)[1], interim_files(interim)[0]
    n_bins = int(np.load(npz_5hz)["time"].max() // bin_s)
    tts, ttd = aggregate(interim, name, np.nan_to_num(lo), np.nan_to_num(hi), n_bins, n_edges, bin_s)
    keep = covered(npz_1hz, n_bins, bin_s, {**config["coverage"], "metric_crs": config["area"]["metric_crs"]})
    trimming = {"bins": n_bins, "kept_bins": int(keep.sum()), "removed_seconds": float((n_bins - keep.sum()) * bin_s)}
    boundaries, tts_parts, ttd_parts, start = [], [], [], 0
    for piece, (a, z) in enumerate(runs_of_true(keep)):
        boundaries.append({"recording": name, "piece": piece, "start": int(start), "end": int(start + z - a),
                           "t_start_s": float(a * bin_s), "t_end_s": float(z * bin_s)})
        start += z - a
        tts_parts.append(tts[a:z])
        ttd_parts.append(ttd[a:z])
    tts, ttd = np.concatenate(tts_parts), np.concatenate(ttd_parts)
    selected = (tts.sum(0) > 0) & (observed_length >= config["clipping"]["min_observed_m"])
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

    print("6/6 writing outputs", flush=True)
    position = {e: k for k, e in enumerate(nodes_idx)}
    adjacency = [{"from": position[i], "to": position[j],
                  "distance": round(float((length[i] + length[j]) / 2), 3)}
                 for i in nodes_idx for j in nodes_idx
                 if i != j and edges.v.values[i] == edges.u.values[j]]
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
        "name": edges["name"].astype(str).values[nodes_idx], "highway": highway,
        "u": edges.u.values[nodes_idx], "v": edges.v.values[nodes_idx],
        "from_m": edges.from_m.values[nodes_idx], "to_m": edges.to_m.values[nodes_idx],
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
    origin_ms = int(np.load(npz_5hz)["time_origin_ms"])
    origin = pd.Timestamp(origin_ms, unit="ms", tz="UTC").tz_convert("America/Los_Angeles")
    metadata = {
        "dataset": "NGSIM US-101 (Los Angeles, southbound)",
        "shape": list(traffic.shape),
        "features": ["average_vehicle_count", "flow_veh_per_h", "speed_kmh"],
        "speed_fill": "none: speed is NaN where observed_mask is False (no vehicle on the segment)",
        "free_flow_kmh": "nodes.csv reference only, not applied",
        "bin_seconds": bin_s, "sample_hz": sampling["matching_hz"],
        "recording_boundaries": boundaries,
        "recordings": {name: {"time_origin": origin.isoformat(), "time_origin_ms_utc": origin_ms,
                              "note": "t = 0 s is the first frame; t_start_s / t_end_s count from it"}},
        "coverage_trim": trimming,
        "excluded_vehicle_types": sorted(sampling["exclude_types"]),
        "network": {"file": paths["network"], "edges_total": n_edges, "nodes_selected": int(len(nodes_idx))},
        "matching_stats": stats,
        "config": config,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float))

    print(f"  tensor {traffic.shape} in {len(boundaries)} piece(s) ({trimming['removed_seconds']:g} s trimmed); "
          f"{len(nodes_idx)} segments ({nodes.clipped.sum()} clipped), {len(adjacency)} links; "
          f"speed NaN {1 - mask.mean():.1%}")
    print(f"  wrote {out_dir}")


if __name__ == "__main__":
    main()
