"""Figures for the I-24 dataset, for one day:

- layout_<day>.png: per direction, where vehicles are (lanes, auxiliary lanes,
  ramps) with the segment breaks and ramp lines, and the flow profile along
  the road with that day's camera gaps shaded;
- speed_<day>.png: mainline speed per segment and bin as a time-space map.

    python -m preprocessing.i24.visualize [--day i24_20221122]

Writes to <output_dir>/visuals/. Needs the cached tracks and matching results
in paths.interim_dir (run preprocess first).
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from preprocessing.pneuma.preprocess import load_config, load_network

from .prepare import CENTRAL, FT, X0_FT, interim_files
from .preprocess import camera_gaps, pass_profiles

MI = 1609.344
SURFACE, INK, INK_2, MUTED, GAP = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#eb6834"
SEQ = LinearSegmentedColormap.from_list("seq", ["#e6f0fc", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SLOW = LinearSegmentedColormap.from_list("slow", ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#e6f0fc"])
DIRECTIONS = (("WB", -1, "Westbound", "← direction of travel"), ("EB", 1, "Eastbound", "direction of travel →"))


def layout(config, day, edges, edges_metric, path):
    length = shapely.length(edges_metric.geometry.values)
    cells = np.maximum(1, np.round(length / config["camera_gaps"]["cell_m"])).astype(int)
    profiles = pass_profiles(Path(config["paths"]["interim_dir"]) / f"pieces_{day}.npz", length, cells)
    observed = camera_gaps(profiles, edges, config["camera_gaps"]["factor"])
    d = np.load(interim_files(config["paths"]["interim_dir"], day)[0])
    x, y, lane = d["x_ft"] * FT / MI, np.abs(d["y_ft"]) * FT, d["lane"]
    hours = float(d["time"].max() - d["time"].min()) / 3600

    fig, axes = plt.subplots(4, 1, figsize=(15, 11), facecolor=SURFACE, sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 1, 1.1, 1], "hspace": 0.34})
    fig.subplots_adjust(left=0.06, right=0.97, top=0.9, bottom=0.06)
    for k, (code, sgn, title, arrow) in enumerate(DIRECTIONS):
        ax, axf = axes[2 * k], axes[2 * k + 1]
        m = np.sign(lane) == sgn
        h, xe, ye = np.histogram2d(x[m], y[m], bins=[np.arange(58.5, 63.0, 20 / MI), np.arange(0, 32, 0.25)])
        ax.pcolormesh(xe, ye, h.T, cmap=SEQ, norm=LogNorm(vmin=1, vmax=h.max()), rasterized=True)
        ax.axhline(config["sampling"]["ramp_zone_m"], color=GAP, lw=0.7, ls=(0, (4, 3)))
        mine = edges[edges.direction == code]
        for row, geom in zip(mine.itertuples(), edges_metric.geometry.values[mine.index]):
            xy = np.asarray(geom.coords)
            if row.highway.endswith("_ramp"):
                ax.plot((xy[:, 0] / FT + X0_FT) * FT / MI, np.abs(xy[:, 1]), color=INK, lw=1.4)
            else:
                ax.axvline(row.from_mi, color=INK, lw=0.5, alpha=0.6)
        ax.set_ylim(31, 0)
        ax.set_ylabel("m from median")
        ax.set_title(f"{title}: vehicle positions (log density), segment breaks and ramp lines, {arrow}",
                     loc="left", fontsize=10.5, color=INK)
        for e in mine.index:
            if mine.loc[e, "highway"].endswith("_ramp"):
                continue
            a, b = mine.loc[e, "from_mi"], mine.loc[e, "to_mi"]
            pos = np.linspace(a, b, len(profiles[e]) + 1)
            mid = (pos[:-1] + pos[1:]) / 2
            axf.plot(mid, profiles[e] / hours, color="#2a78d6", lw=1.1)
            for c in np.flatnonzero(~observed[e]):
                axf.axvspan(min(pos[c], pos[c + 1]), max(pos[c], pos[c + 1]), color=GAP, alpha=0.35, lw=0)
            axf.axvline(a, color=MUTED, lw=0.4)
        axf.set_ylabel("flow (veh/h)")
        axf.set_title(f"{title}: mainline flow every 10 m; shaded = camera gaps left out (< "
                      f"{config['camera_gaps']['factor']:.0%} of the section level)", loc="left", fontsize=10.5,
                      color=INK)
        for a in (ax, axf):
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
    axes[-1].set_xlabel("mile marker")
    axes[-1].set_xlim(58.5, 63.0)
    date = datetime.fromtimestamp(float(d["t0_epoch"]), CENTRAL)
    fig.text(0.06, 0.965, f"I-24 MOTION, {date:%Y-%m-%d}: segment layout and camera gaps", fontsize=14,
             color=INK, va="top")
    fig.text(0.06, 0.935, "Dashed line: ramp lanes beyond it are matched to ramps, everything inside to the "
             "mainline (auxiliary lanes included).", fontsize=9, color=INK_2, va="top")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def speed_map(config, day, path):
    out_dir = Path(config["paths"]["output_dir"])
    meta = json.loads((out_dir / "metadata.json").read_text())
    nodes = pd.read_csv(out_dir / "nodes.csv")
    traffic = np.load(out_dir / "traffic.npz")["traffic"]
    bin_s = meta["bin_seconds"]
    pieces = [b for b in meta["recording_boundaries"] if b["recording"] == day]
    origin = datetime.fromisoformat(meta["recordings"][day]["time_origin"])
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), facecolor=SURFACE, sharex=True)
    fig.subplots_adjust(left=0.07, right=0.9, top=0.89, bottom=0.07, hspace=0.25)
    for ax, (code, sgn, title, _) in zip(axes, DIRECTIONS):
        main = nodes[(nodes.direction == code) & nodes.highway.str.endswith("_main")]
        main = main.sort_values("from_mi", ascending=sgn > 0)
        for p in pieces:
            hours = origin.hour + origin.minute / 60 + (p["t_start_s"] + np.arange(p["end"] - p["start"] + 1)
                                                        * bin_s) / 3600
            edges_mi = np.r_[main.from_mi.values, main.to_mi.values[-1]]
            order = np.argsort(edges_mi)
            values = traffic[p["start"]:p["end"], main.node_id.values, 2]
            if sgn < 0:  # rows from low to high mile marker for pcolormesh
                values = values[:, ::-1]
            mesh = ax.pcolormesh(hours, edges_mi[order], values.T, cmap=SLOW, vmin=0, vmax=110,
                                 shading="flat", rasterized=True)
        ax.set_ylabel("mile marker")
        ax.set_title(f"{title} mainline speed per segment and {bin_s:g} s bin (dark = slow; travel "
                     f"{'towards lower' if sgn < 0 else 'towards higher'} mile markers)", loc="left",
                     fontsize=10.5, color=INK)
    axes[-1].set_xlabel("hour of day (CST)")
    cax = fig.add_axes([0.92, 0.07, 0.012, 0.82])
    bar = fig.colorbar(mesh, cax=cax)
    bar.set_label("speed (km/h)", color=INK_2)
    bar.outline.set_visible(False)
    fig.text(0.07, 0.96, f"I-24 MOTION, {origin:%Y-%m-%d}: time-space speed", fontsize=14, color=INK, va="top")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/i24/config.yaml")
    parser.add_argument("--day", default="i24_20221122")
    args = parser.parse_args()
    config = load_config(args.config)
    edges, edges_metric = load_network(config)
    visuals = Path(config["paths"]["output_dir"]) / "visuals"
    visuals.mkdir(parents=True, exist_ok=True)
    layout(config, args.day, edges, edges_metric, visuals / f"layout_{args.day}.png")
    speed_map(config, args.day, visuals / f"speed_{args.day}.png")
    print(f"wrote {visuals / f'layout_{args.day}.png'} and {visuals / f'speed_{args.day}.png'}")


if __name__ == "__main__":
    main()
