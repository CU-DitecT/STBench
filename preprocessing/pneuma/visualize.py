"""Figures for the processed pNEUMA dataset.

    python -m preprocessing.pneuma.visualize [--recording 20181024_dX_0900_0930]
        [--parts summary,segments,vehicles] [--no-satellite]

summary   recordings_overview.png: vehicles and space-mean speed of every kept
          recording over time (trimmed periods in grey)
segments  segments_<recording>.gif: count / flow / speed on every segment, 5 s bins
vehicles  vehicles_<recording>.gif: 3 minutes of trajectories over a zoom window,
          segments coloured by their current count (satellite basemap optional,
          downloaded from Esri World Imagery via contextily)
GIFs are re-encoded with ffmpeg (smaller GIF + MP4) when ffmpeg is installed.
"""
import argparse
import json
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from pyproj import Transformer
from shapely.ops import substring

from .prepare import interim_path

SURFACE, INK, INK_2, MUTED, FAINT, EMPTY = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3de", "#c9c8c3"
BLUE = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
ORANGE = LinearSegmentedColormap.from_list("orange", ["#fbe0d3", "#f4a37f", "#eb6834", "#b8461b", "#7a2c0f"])
SPEED = LinearSegmentedColormap.from_list("speed", ["#7a2c0f", "#b8461b", "#eb6834", "#f4a37f", "#fbe0d3"])
ZOOM = (23.7315, 37.9800, 23.7370, 37.9840)  # Akadimias / Panepistimiou
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK_2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})


class Dataset:
    def __init__(self, config):
        out = Path(config["paths"]["output_dir"])
        data = np.load(out / "traffic.npz")
        self.meta = json.loads((out / "metadata.json").read_text())
        self.nodes = pd.read_csv(out / "nodes.csv")
        self.count, self.flow, self.speed = (data["traffic"][..., k] for k in range(3))
        self.bin = self.meta["bin_seconds"]
        self.interim = config["paths"]["interim_dir"]
        edges = gpd.read_file(config["paths"]["network"])
        metric = edges.to_crs(config["area"]["metric_crs"])
        to_lonlat = Transformer.from_crs(config["area"]["metric_crs"], 4326, always_xy=True)
        self.background = [np.asarray(g.coords) for g in edges.geometry]
        self.observed = []
        for row in self.nodes.itertuples():
            part = substring(metric.geometry.values[row.edge_id], row.observed_from_m, row.observed_to_m)
            x, y = np.asarray(part.coords).T
            self.observed.append(np.column_stack(to_lonlat.transform(x, y)))
        xy = np.vstack(self.observed)
        self.extent = (xy[:, 0].min() - 0.0004, xy[:, 0].max() + 0.0004,
                       xy[:, 1].min() - 0.0004, xy[:, 1].max() + 0.0004)
        self.pieces = {}
        for b in self.meta["recording_boundaries"]:
            self.pieces.setdefault(b["recording"], []).append(b)

    def longest_piece(self, recording):
        return max(self.pieces[recording], key=lambda b: b["end"] - b["start"])


def start_clock(name):
    day, window = name.split("_")[0], name.split("_")[2]
    return datetime.strptime(day + window, "%Y%m%d%H%M")


def base_map(ax, ds, extent):
    ax.set_facecolor(SURFACE)
    ax.add_collection(LineCollection(ds.background, colors=FAINT, linewidths=0.6, zorder=1))
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(1 / np.cos(np.radians(37.984)))
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def colorbar(figure, ax, cmap, norm, label):
    bar = figure.colorbar(ScalarMappable(norm, cmap), ax=ax, orientation="horizontal",
                          fraction=0.045, pad=0.02, aspect=28)
    bar.set_label(label, fontsize=8.5, color=INK_2)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, color=MUTED, labelcolor=MUTED)


def summary_png(ds, out):
    lengths = ds.nodes.observed_length_m.values
    names = list(ds.pieces)
    longest = int(max(max(b["t_end_s"] for b in ds.pieces[n]) for n in names) // ds.bin)
    rows = {"count": np.full((len(names), longest), np.nan), "speed": np.full((len(names), longest), np.nan)}
    for r, name in enumerate(names):
        for b in ds.pieces[name]:
            s, e, a = b["start"], b["end"], int(b["t_start_s"] // ds.bin)
            tts = ds.count[s:e] * ds.bin
            ttd = ds.flow[s:e] * lengths * ds.bin / 3600.0
            rows["speed"][r, a:a + e - s] = ttd.sum(1) / np.maximum(tts.sum(1), 1e-9) * 3.6
            rows["count"][r, a:a + e - s] = ds.count[s:e].sum(1)
    labels = [f"{n[4:6]}-{n[6:8]} {n[12:14]}:{n[14:16]}" for n in names]
    figure, axes = plt.subplots(2, 1, figsize=(12, 9.5), facecolor=SURFACE)
    figure.subplots_adjust(left=0.1, right=0.97, top=0.9, bottom=0.07, hspace=0.32)
    for ax, key, cmap, title, label in (
        (axes[0], "count", BLUE, f"Vehicles on the {len(ds.nodes)} segments", "vehicles"),
        (axes[1], "speed", SPEED, "Network space-mean speed (darker = slower)", "km/h"),
    ):
        ax.set_facecolor("#f1f0ec")
        image = ax.imshow(np.ma.masked_invalid(rows[key]), aspect="auto", cmap=cmap,
                          extent=(0, longest * ds.bin / 60, len(names) - 0.5, -0.5),
                          interpolation="nearest")
        ax.set_yticks(range(len(names)), labels, fontsize=8)
        ax.set_xlabel("minutes into recording")
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row in range(1, len(names)):
            if names[row][:8] != names[row - 1][:8]:
                ax.axhline(row - 0.5, color=SURFACE, lw=2.5)
        bar = figure.colorbar(image, ax=ax, fraction=0.025, pad=0.01)
        bar.set_label(label, fontsize=8.5, color=INK_2)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8, color=MUTED, labelcolor=MUTED)
    kept = sum(b["end"] - b["start"] for b in ds.meta["recording_boundaries"])
    figure.text(0.1, 0.965, f"pNEUMA processed dataset: {len(names)} recordings trimmed to full drone coverage",
                fontsize=13, color=INK, va="top")
    figure.text(0.1, 0.935, f"{kept} kept 5 s bins in {len(ds.meta['recording_boundaries'])} pieces; "
                "grey = trimmed (drones not all recording) or after the recording ends.",
                fontsize=9, color=INK_2, va="top")
    path = out / "recordings_overview.png"
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(figure)
    return path


def segments_gif(ds, recording, out):
    piece = ds.longest_piece(recording)
    start, end = piece["start"], piece["end"]
    clock0 = start_clock(recording) + timedelta(seconds=piece["t_start_s"])
    panels = [
        (ds.count, BLUE, Normalize(0, np.nanpercentile(ds.count, 99)), "Average vehicle count", "vehicles on the segment"),
        (ds.flow, ORANGE, Normalize(0, np.nanpercentile(ds.flow, 98)), "Flow", "veh/h"),
        (ds.speed, SPEED, Normalize(0, 45), "Speed (grey = no vehicle)", "km/h, darker = slower"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 6.4), facecolor=SURFACE)
    figure.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.04, wspace=0.03)
    collections = []
    for ax, (values, cmap, norm, title, label) in zip(axes, panels):
        base_map(ax, ds, ds.extent)
        lc = LineCollection(ds.observed, linewidths=2.6, capstyle="round", zorder=2)
        ax.add_collection(lc)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        colorbar(figure, ax, cmap, norm, label)
        collections.append((lc, values, cmap, norm))
    heading = figure.text(0.01, 0.965, "", fontsize=13, color=INK, va="top")
    sub = figure.text(0.01, 0.925, "", fontsize=9, color=INK_2, va="top")

    def draw(k):
        t = start + k
        for lc, values, cmap, norm in collections:
            v = values[t]
            colours = cmap(norm(np.nan_to_num(v)))
            colours[np.isnan(v)] = to_rgba(EMPTY)
            lc.set_color(colours)
        clock = clock0 + timedelta(seconds=k * ds.bin)
        heading.set_text(f"pNEUMA {clock:%Y-%m-%d}  {clock:%H:%M:%S}  (5 s bins)")
        total = ds.count[t].sum()
        mean_speed = np.nansum(np.nan_to_num(ds.speed[t]) * ds.count[t]) / max(total, 1e-9)
        sub.set_text(f"{len(ds.nodes)} segments, clipped ones drawn over their observed stretch only · "
                     f"{total:.0f} vehicles on the network · time-weighted mean speed {mean_speed:.1f} km/h")

    path = out / f"segments_{recording}.gif"
    FuncAnimation(figure, draw, frames=end - start).save(path, writer=PillowWriter(fps=8), dpi=85)
    plt.close(figure)
    return path


def vehicles_gif(ds, recording, out, satellite=True, window=ZOOM, minutes=(4.0, 7.0)):
    piece = ds.longest_piece(recording)
    start, end, offset = piece["start"], piece["end"], piece["t_start_s"]
    clock0 = start_clock(recording)
    d = np.load(interim_path(ds.interim, recording, 1))
    types = d["type_names"][d["type"]]
    included = ~np.isin(types, ["Motorcycle", "Bicycle", "Pedestrian"])
    inside = ((d["lon"] > window[0]) & (d["lon"] < window[2]) &
              (d["lat"] > window[1]) & (d["lat"] < window[3]))
    seconds = np.round(d["time"]).astype(int)
    norm = Normalize(0, 15)
    figure, ax = plt.subplots(figsize=(8.2, 7.2), facecolor=SURFACE)
    figure.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.08)
    extent = (window[0], window[2], window[1], window[3])
    base_map(ax, ds, extent)
    if satellite:
        try:
            import contextily as cx
            img, ext = cx.bounds2img(*window, zoom=18, source=cx.providers.Esri.WorldImagery, ll=True)
            ll = Transformer.from_crs(3857, 4326, always_xy=True)
            left, bottom = ll.transform(ext[0], ext[2])
            right, top = ll.transform(ext[1], ext[3])
            ax.imshow(img, extent=(left, right, bottom, top), zorder=0)
            ax.imshow(np.ones((2, 2, 3)), extent=(left, right, bottom, top), alpha=0.55, zorder=0.5)
            ax.text(0.995, 0.005, "Imagery © Esri World Imagery", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=7, color=INK_2, zorder=5)
        except Exception as error:  # offline or contextily missing: plain background
            print(f"  satellite basemap skipped: {error}")
    lc = LineCollection(ds.observed, linewidths=5, alpha=0.85, capstyle="round", zorder=2)
    ax.add_collection(lc)
    motorcycles = ax.scatter([], [], s=16, facecolors="none", edgecolors=INK_2, linewidths=0.9, zorder=3)
    vehicles = ax.scatter([], [], s=22, color=INK, edgecolors=SURFACE, linewidths=0.6, zorder=4)
    colorbar(figure, ax, BLUE, norm, "average vehicle count on the segment, current 5 s bin")
    heading = figure.text(0.01, 0.965, "", fontsize=12.5, color=INK, va="top")
    figure.text(0.01, 0.925, "Black dots: cars, taxis, buses, trucks (counted). Open rings: motorcycles "
                "(excluded). 1 s per frame.", fontsize=9, color=INK_2, va="top")

    def draw(second):
        k = start + min(max(int((second - offset) // ds.bin), 0), end - start - 1)
        lc.set_color(BLUE(norm(ds.count[k])))
        now = (seconds == second) & inside
        vehicles.set_offsets(np.column_stack([d["lon"][now & included], d["lat"][now & included]]))
        motorcycles.set_offsets(np.column_stack([d["lon"][now & ~included], d["lat"][now & ~included]]))
        heading.set_text(f"Vehicles to segment counts · {clock0 + timedelta(seconds=int(second)):%Y-%m-%d %H:%M:%S}")

    frames = np.arange(int(minutes[0] * 60), int(minutes[1] * 60))
    path = out / f"vehicles_{recording}.gif"
    FuncAnimation(figure, draw, frames=frames).save(path, writer=PillowWriter(fps=10), dpi=85)
    plt.close(figure)
    return path


def compress(path):
    """Smaller GIF (global palette, changed regions only) and an MP4 via ffmpeg."""
    if not shutil.which("ffmpeg"):
        return [path]
    small, mp4 = path.with_suffix(".small.gif"), path.with_suffix(".mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-vf",
                    "split[a][b];[a]palettegen=stats_mode=diff:max_colors=128[p];"
                    "[b][p]paletteuse=dither=none:diff_mode=rectangle", str(small)], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-movflags", "+faststart",
                    "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264", "-crf", "22", str(mp4)], check=True)
    small.replace(path)
    return [path, mp4]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/pneuma/config.yaml")
    parser.add_argument("--recording", default="20181024_dX_0900_0930")
    parser.add_argument("--parts", default="summary,segments,vehicles")
    parser.add_argument("--out", help="defaults to <output_dir>/visuals")
    parser.add_argument("--no-satellite", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ds = Dataset(config)
    out = Path(args.out or Path(config["paths"]["output_dir"]) / "visuals")
    out.mkdir(parents=True, exist_ok=True)
    for part in args.parts.split(","):
        if part == "summary":
            paths = [summary_png(ds, out)]
        elif part == "segments":
            paths = compress(segments_gif(ds, args.recording, out))
        elif part == "vehicles":
            paths = compress(vehicles_gif(ds, args.recording, out, satellite=not args.no_satellite))
        else:
            raise SystemExit(f"unknown part {part!r}")
        for path in paths:
            print(f"  {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
