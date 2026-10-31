"""Figure for the NGSIM dataset: the segments over the trajectories in road
coordinates (top) and mainline speed as a time-space map (bottom).

    python -m preprocessing.ngsim.visualize [--config preprocessing/ngsim/config.yaml]

Writes <output_dir>/visuals/overview.png. Needs the cached 1 Hz tracks in
paths.interim_dir (run preprocess first).
"""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from pyproj import Transformer
from scipy.spatial import cKDTree

from preprocessing.pneuma.preprocess import load_config

from .prepare import STATE_PLANE, interim_files

FT = 0.3048
SURFACE, INK, INK_2 = "#fcfcfb", "#0b0b0b", "#52514e"
LANE_COLOR = {"mainline": "#c9c8c3", "auxiliary": "#e8a33d", "on-ramp": "#2a78d6", "off-ramp": "#1baf7a"}
BOX = {"motorway": "#2a78d6", "motorway_link": "#1baf7a"}
SLOW = LinearSegmentedColormap.from_list("slow", ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#e6f0fc"])


def road_coordinates(edges, x, y):
    """(along, lateral) in metres: along = position on the chained mainline
    centreline (from_m of its first piece + arc length), lateral = + to the right."""
    main = edges[edges.highway == "motorway"].sort_values("from_m")
    line = np.vstack([np.asarray(g.coords) * FT for g in main.geometry])
    line = line[np.r_[True, np.hypot(*np.diff(line, axis=0).T) > 1e-6]]  # pieces share end points
    seg = np.hypot(*np.diff(line, axis=0).T)
    arc = main.from_m.iloc[0] + np.r_[0, np.cumsum(seg)]
    tangent = np.diff(line, axis=0) / seg[:, None]
    dense_s = np.linspace(arc[0] - 30, arc[-1] + 30, 8000)
    dense = np.column_stack([np.interp(dense_s, arc, line[:, 0]), np.interp(dense_s, arc, line[:, 1])])
    before, after = dense_s < arc[0], dense_s > arc[-1]  # extend straight beyond the ends
    dense[before] = line[0] + np.outer(dense_s[before] - arc[0], tangent[0])
    dense[after] = line[-1] + np.outer(dense_s[after] - arc[-1], tangent[-1])
    xy = np.column_stack([x, y]) * FT
    _, idx = cKDTree(dense).query(xy)
    k = np.clip(np.searchsorted(arc, dense_s[idx]) - 1, 0, len(tangent) - 1)
    rel = xy - dense[idx]
    return dense_s[idx], rel[:, 0] * tangent[k, 1] - rel[:, 1] * tangent[k, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/ngsim/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    out_dir = Path(config["paths"]["output_dir"])
    edges = gpd.read_file(config["paths"]["network"]).to_crs(STATE_PLANE)
    nodes = pd.read_csv(out_dir / "nodes.csv")
    traffic = np.load(out_dir / "traffic.npz")["traffic"]
    meta = json.loads((out_dir / "metadata.json").read_text())
    d = np.load(interim_files(config["paths"]["interim_dir"])[0])
    x, y = Transformer.from_crs(4326, STATE_PLANE, always_xy=True).transform(d["lon"], d["lat"])
    along, lateral = road_coordinates(edges, x, y)
    lane = d["lane"]
    group = np.select([lane <= 5, lane == 6, lane == 7], ["mainline", "auxiliary", "on-ramp"], "off-ramp")
    on_ramp = edges[edges["name"].str.startswith("on-ramp")].iloc[0]
    off_ramp = edges[edges["name"].str.startswith("off-ramp")].iloc[0]

    fig = plt.figure(figsize=(15, 9.6), facecolor=SURFACE)
    ax = fig.add_axes([0.05, 0.58, 0.93, 0.27], facecolor=SURFACE)
    for g, color in LANE_COLOR.items():
        m = group == g
        ax.scatter(along[m][::3], lateral[m][::3], s=0.6, color=color, alpha=0.5 if g == "mainline" else 0.8,
                   linewidths=0, rasterized=True, zorder=1)
    band = {g: np.percentile(lateral[group == g], [1, 99]) for g in LANE_COLOR}
    main_band = (band["mainline"][0], max(band["mainline"][1], band["auxiliary"][1]))
    for row in nodes.itertuples():
        lo, hi = row.from_m + row.observed_from_m, row.from_m + row.observed_to_m
        mainline = row.highway == "motorway"
        y0, y1 = main_band if mainline else band["on-ramp" if row.name.startswith("on-ramp") else "off-ramp"]
        ax.add_patch(Rectangle((lo, y0 - 0.6), hi - lo, y1 - y0 + 1.2, fill=False, ec=BOX[row.highway], lw=1.6,
                               zorder=3))
        ax.text((lo + hi) / 2, (y0 + y1) / 2 if mainline else y1 + 2.2, str(row.node_id), ha="center",
                va="center", fontsize=9, color=INK, zorder=4,
                bbox={"boxstyle": "circle,pad=0.18", "fc": SURFACE, "ec": BOX[row.highway], "lw": 1.1})
    for label, at in (("merge", on_ramp.to_m), ("diverge", off_ramp.from_m)):
        ax.axvline(at, color=INK, lw=0.8, ls=(0, (4, 3)), zorder=2)
        ax.text(at + 3, main_band[0] - 1.6, f"{label} {at:.0f} m", ha="left", va="bottom", fontsize=8.5, color=INK)
    ax.set_ylim(max(band["on-ramp"][1], band["off-ramp"][1]) + 5, main_band[0] - 5)
    ax.set_xlim(nodes.from_m.min() - 40, nodes.to_m.max() + 10)
    ax.set_ylabel("lateral (m)")
    ax.set_xlabel("distance along the centreline, direction of travel → (m)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=6, label=g) for g, c in LANE_COLOR.items()]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=4, frameon=False, fontsize=9)

    mainline = nodes[nodes.highway == "motorway"].sort_values("from_m")
    bin_s = meta["bin_seconds"]
    piece = meta["recording_boundaries"][0]
    ax2 = fig.add_axes([0.05, 0.07, 0.86, 0.36], facecolor=SURFACE)
    minutes = (piece["t_start_s"] + np.arange(piece["end"] - piece["start"] + 1) * bin_s) / 60
    rows = traffic[piece["start"]:piece["end"], mainline.node_id.values, 2]
    mesh = ax2.pcolormesh(minutes, list(mainline.from_m) + [mainline.to_m.iloc[-1]], rows.T, cmap=SLOW, vmin=0,
                          vmax=70, shading="flat", rasterized=True)
    for at in (on_ramp.to_m, off_ramp.from_m):
        ax2.axhline(at, color=SURFACE, lw=0.8, ls=(0, (4, 3)))
    origin = pd.Timestamp(meta["recordings"]["ngsim101"]["time_origin"])
    ax2.set_xlabel(f"minutes after {origin:%H:%M:%S} ({origin:%d %B %Y})")
    ax2.set_ylabel("distance along the centreline (m)")
    ax2.set_title(f"Mainline speed per segment and {bin_s:g} s bin (dark = slow). Dark bands sloping down to the "
                  "right are stop-and-go waves travelling upstream.", loc="left", fontsize=10, color=INK)
    cax = fig.add_axes([0.925, 0.07, 0.012, 0.36])
    bar = fig.colorbar(mesh, cax=cax)
    bar.set_label("speed (km/h)", color=INK_2)
    bar.outline.set_visible(False)
    lengths = mainline.observed_length_m
    fig.text(0.05, 0.975, f"NGSIM US-101: {len(nodes)} segments, ramps joining at segment breaks", fontsize=14,
             color=INK, va="top")
    fig.text(0.05, 0.945, "Top: boxes are the observed stretch of each segment (graph node); lateral axis "
             f"stretched, lane 1 (median side) at the top. {len(mainline)} mainline pieces of "
             f"{lengths.min():.0f}-{lengths.max():.0f} m.", fontsize=9, color=INK_2, va="top")
    visuals = out_dir / "visuals"
    visuals.mkdir(exist_ok=True)
    fig.savefig(visuals / "overview.png", dpi=150, facecolor=SURFACE)
    print(f"wrote {visuals / 'overview.png'}")


if __name__ == "__main__":
    main()
