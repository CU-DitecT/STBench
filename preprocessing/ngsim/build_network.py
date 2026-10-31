"""NGSIM US-101 road network, derived from the trajectories: 21 mainline
segments of nearly equal length plus the on-ramp and the off-ramp, which join
the mainline exactly at segment breaks.

    python -m preprocessing.ngsim.build_network [--config preprocessing/ngsim/config.yaml]

Writes network/edges.geojson (committed; rebuilding it reproduces that file).

- Centreline: lane 3 (the middle of lanes 1-5), first as a cubic in Local_Y,
  then as medians of lane-3 positions in 5 m bins along that curve, smoothed
  over 25 m and extended straight by 40 m at both ends.
- Positions along the road are distances along the centreline from the Global
  coordinates. Local_Y is not used for them: it is shifted by up to 12 m
  between the three 15-minute files, while Global positions put the merge at
  the same place in all three.
- Merge / diverge: median position where vehicles' lane code turns 7 -> 6
  (on-ramp -> auxiliary lane) and 6 -> 8 (auxiliary lane -> off-ramp).
- The mainline runs over the 0.5-99.5th percentile of mainline positions; the
  three parts (upstream, weaving section, downstream) are split into equal
  pieces, with the 21 pieces shared out in proportion to the parts' lengths.
- Ramps: lane 7 / lane 8 positions as quadratics of the along-position; the
  on-ramp ends at the merge break, the off-ramp starts at the diverge break.
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from preprocessing.pneuma.geo_io import write_geojson
from preprocessing.pneuma.preprocess import load_config

from .prepare import STATE_PLANE, load

FT = 0.3048
MAINLINE_SEGMENTS = 21
NETWORK = Path(__file__).parent / "network"


def shares(lengths, total):
    """Split `total` pieces over parts in proportion to their lengths (largest remainder)."""
    exact = np.asarray(lengths) / sum(lengths) * total
    counts = np.floor(exact).astype(int)
    for k in np.argsort(-(exact - counts))[: total - counts.sum()]:
        counts[k] += 1
    return counts


def build(frame):
    xy = frame[["Global_X", "Global_Y"]].values * FT  # metres in the state plane
    lane = frame.Lane_ID.values

    # centreline, first pass: lane 3 as a cubic in Local_Y (shape only)
    d3 = frame[lane == 3]
    fx = np.polyfit(d3.Local_Y.values * FT, d3.Global_X.values * FT, 3)
    fy = np.polyfit(d3.Local_Y.values * FT, d3.Global_Y.values * FT, 3)
    param = np.linspace(-30, 700, 14601)
    cx, cy = np.polyval(fx, param), np.polyval(fy, param)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(cx), np.diff(cy)))]
    _, idx = cKDTree(np.column_stack([cx, cy])).query(xy)
    # second pass: medians of lane 3 in 5 m bins of the first-pass arc, lightly smoothed
    bins = (arc[idx[lane == 3]] // 5).astype(int)
    med = pd.DataFrame({"b": bins, "x": xy[lane == 3, 0], "y": xy[lane == 3, 1]}).groupby("b").median()
    med = med[pd.Series(bins).value_counts().reindex(med.index) >= 200]
    med = med.rolling(5, center=True, min_periods=1).mean()
    kx, ky = med.x.values, med.y.values
    seg = np.hypot(np.diff(kx), np.diff(ky))
    knot = np.r_[0, np.cumsum(seg)]
    fine = np.linspace(0, knot[-1], int(knot[-1] / 0.05) + 1)
    t_first = np.array([kx[1] - kx[0], ky[1] - ky[0]]) / seg[0]
    t_last = np.array([kx[-1] - kx[-2], ky[-1] - ky[-2]]) / seg[-1]
    ext = np.arange(0.05, 40, 0.05)  # straight 40 m extensions beyond the data
    cx = np.r_[kx[0] - t_first[0] * ext[::-1], np.interp(fine, knot, kx), kx[-1] + t_last[0] * ext]
    cy = np.r_[ky[0] - t_first[1] * ext[::-1], np.interp(fine, knot, ky), ky[-1] + t_last[1] * ext]
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(cx), np.diff(cy)))]
    dist, idx = cKDTree(np.column_stack([cx, cy])).query(xy)
    arc -= arc[idx[lane <= 5]].min()  # along = 0 at the first mainline sample
    along = arc[idx]

    vehicle = frame.Vehicle_ID.values
    same = (vehicle[1:] == vehicle[:-1]) & (np.diff(frame.Global_Time.values) <= 1000)

    def transition(a, b):
        m = same & (lane[:-1] == a) & (lane[1:] == b)
        return float(np.median((along[:-1][m] + along[1:][m]) / 2))

    def centre(a, b):
        k = (arc >= a) & (arc <= b)
        return np.column_stack([np.r_[np.interp(a, arc, cx), cx[k], np.interp(b, arc, cx)],
                                np.r_[np.interp(a, arc, cy), cy[k], np.interp(b, arc, cy)]])[::20]

    def ramp(lane_id, a, b):
        m = lane == lane_id
        s = np.linspace(a, b, max(2, int((b - a) / 2) + 1))
        return np.column_stack([np.polyval(np.polyfit(along[m], xy[m, 0], 2), s),
                                np.polyval(np.polyfit(along[m], xy[m, 1], 2), s)])

    merge, diverge = round(transition(7, 6), 1), round(transition(6, 8), 1)
    start, end = np.percentile(along[lane <= 5], [0.5, 99.5]).round(1)
    parts = ((start, merge), (merge, diverge), (diverge, end))
    breaks = []
    for (a, b), n in zip(parts, shares([b - a for a, b in parts], MAINLINE_SEGMENTS)):
        breaks += list(np.linspace(a, b, n + 1)[:-1])
    breaks = [round(float(v), 2) for v in breaks + [end]]
    on_start = round(float(np.percentile(along[lane == 7], 0.5)), 1)
    off_end = round(float(np.percentile(along[lane == 8], 99.5)), 1)

    rows, geoms = [], []
    for k, (a, b) in enumerate(zip(breaks[:-1], breaks[1:])):
        line = centre(a, b)
        line[0] = (np.interp(a, arc, cx), np.interp(a, arc, cy))
        line[-1] = (np.interp(b, arc, cx), np.interp(b, arc, cy))
        rows.append({"name": f"mainline {k + 1:02d}", "highway": "motorway", "u": k, "v": k + 1,
                     "from_m": a, "to_m": b})
        geoms.append(LineString(line))
    i_merge, i_diverge, n_main = breaks.index(merge), breaks.index(diverge), len(breaks)
    rows.append({"name": "on-ramp (Ventura Blvd)", "highway": "motorway_link", "u": n_main, "v": i_merge,
                 "from_m": on_start, "to_m": merge})
    geoms.append(LineString(ramp(7, on_start, merge)))
    rows.append({"name": "off-ramp (Cahuenga Blvd)", "highway": "motorway_link", "u": i_diverge,
                 "v": n_main + 1, "from_m": diverge, "to_m": off_end})
    geoms.append(LineString(ramp(8, diverge, off_end)))
    geoms = [LineString(np.asarray(g.coords) / FT) for g in geoms]  # back to state-plane feet
    edges = gpd.GeoDataFrame(rows, geometry=geoms, crs=STATE_PLANE).to_crs(4326)
    edges.insert(0, "edge_id", np.arange(len(edges)))
    edges["key"] = 0
    fit = float(np.median(dist[lane == 3]))
    return edges, merge, diverge, (start, end), fit


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/ngsim/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    frame, _ = load(config["paths"]["raw_file"])
    edges, merge, diverge, (start, end), fit = build(frame)
    write_geojson(edges, NETWORK / "edges.geojson", "edges")
    lengths = edges.to_crs(config["area"]["metric_crs"]).length
    print(f"lane 3 to centreline: median {fit:.2f} m; merge {merge} m, diverge {diverge} m, "
          f"mainline {start}-{end} m along the centreline")
    print(pd.DataFrame({"edge": edges.edge_id, "name": edges["name"], "u": edges.u, "v": edges.v,
                        "from_m": edges.from_m, "to_m": edges.to_m, "length_m": lengths.round(1)}).to_string(index=False))


if __name__ == "__main__":
    main()
