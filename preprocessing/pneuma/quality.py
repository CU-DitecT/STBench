"""Recording-level quality checks: study-area extent, georeferencing drift,
and per-bin drone coverage."""
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.ndimage import binary_dilation


def extent_check(interim, recordings, bbox):
    """Share of 1 Hz points outside the study bbox, per recording."""
    outside = {}
    for name in recordings:
        d = np.load(interim(name, 1))
        inside = ((d["lon"] >= bbox[0]) & (d["lon"] <= bbox[2]) &
                  (d["lat"] >= bbox[1]) & (d["lat"] <= bbox[3]))
        outside[name] = float(1 - inside.mean())
    return outside


def drift_check(interim, recordings, edges_metric, metric_crs, cell=3.0, moving_kmh=10.0,
                orphan_share=0.01, on_road_share=0.5, on_road_m=8.0):
    """Flag recordings with georeferencing drift.

    Moving traffic (1 Hz, > moving_kmh) of each recording is rasterised to
    `cell` m cells. Points in cells that no other recording ever drives
    through (after a one-cell dilation) are "orphans". A misaligned drone puts
    traffic on rooftops: many orphans, few of them near a mapped road.
    """
    to_metric = Transformer.from_crs(4326, metric_crs, always_xy=True)
    tree = shapely.STRtree(edges_metric.geometry.values)
    xy = {}
    for name in recordings:
        d = np.load(interim(name, 1))
        m = d["speed"] > moving_kmh
        xy[name] = to_metric.transform(d["lon"][m], d["lat"][m])
    x0 = min(v[0].min() for v in xy.values())
    y0 = min(v[1].min() for v in xy.values())
    shape = (int((max(v[0].max() for v in xy.values()) - x0) // cell) + 2,
             int((max(v[1].max() for v in xy.values()) - y0) // cell) + 2)
    index, grids = {}, {}
    for name, (x, y) in xy.items():
        i, j = ((x - x0) // cell).astype(int), ((y - y0) // cell).astype(int)
        g = np.zeros(shape, dtype=np.int32)
        np.add.at(g, (i, j), 1)
        index[name], grids[name] = (i, j), g
    total = sum(grids.values())
    rows = []
    for name in recordings:
        others = binary_dilation((total - grids[name]) > 0, iterations=1)
        i, j = index[name]
        orphan = ~others[i, j]
        x, y = xy[name][0][orphan], xy[name][1][orphan]
        on_road = np.nan
        if orphan.any():
            _, d = tree.query_nearest(shapely.points(x, y), return_distance=True, all_matches=False)
            on_road = float(np.mean(d <= on_road_m))
        share = float(orphan.mean())
        rows.append({"recording": name, "moving_points": int(len(orphan)), "orphan_share": share,
                     "orphan_on_road_share": on_road,
                     "drifted": bool(share > orphan_share and on_road < on_road_share)})
    return pd.DataFrame(rows)


def coverage(npz_path, n_bins, origin, metric_crs, cell=40.0, bin_seconds=5.0, active_share=0.5):
    """Per-bin drone coverage: share of the recording's normally active cells
    (seen in >= active_share of bins) containing any tracked object, all
    vehicle types and parked vehicles included."""
    d = np.load(npz_path)
    to_metric = Transformer.from_crs(4326, metric_crs, always_xy=True)
    x0, y0 = to_metric.transform(*origin)
    x, y = to_metric.transform(d["lon"], d["lat"])
    cell_id = ((x - x0) // cell).astype(np.int64) * 1000 + ((y - y0) // cell).astype(np.int64)
    b = (d["time"] // bin_seconds).astype(np.int64)
    ok = b < n_bins
    pairs = np.unique(np.stack([b[ok], cell_id[ok]]), axis=1)
    cells, inverse = np.unique(pairs[1], return_inverse=True)
    seen = np.zeros((n_bins, len(cells)), dtype=bool)
    seen[pairs[0], inverse] = True
    active = seen.mean(0) >= active_share
    return seen[:, active].mean(1), int(active.sum())


def runs_of_true(mask):
    """[(start, stop)] of consecutive True values; stop is exclusive."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def covered_bins(cov, factor=0.9, margin_bins=1, min_piece_bins=24):
    """Bins where the drones cover the area: coverage >= factor x the
    recording's median, removed periods widened by margin_bins, and kept
    pieces of at least min_piece_bins."""
    bad = cov < factor * np.median(cov)
    grown = bad.copy()
    for k in range(1, margin_bins + 1):
        grown[:-k] |= bad[k:]
        grown[k:] |= bad[:-k]
    keep = np.zeros(len(cov), dtype=bool)
    for a, z in runs_of_true(~grown):
        if z - a >= min_piece_bins:
            keep[a:z] = True
    return keep
