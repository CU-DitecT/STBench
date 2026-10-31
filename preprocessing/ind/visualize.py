"""Figures for the inD dataset: average vehicle count per segment over one
recording (2 x 4 small multiples) and a video of the vehicles with every
segment coloured and labelled by its count in the current bin.

    python -m preprocessing.ind.visualize [--recording ind21] [--start 1040] [--seconds 180]

Writes counts_<recording>.png and counts_<recording>.mp4 (needs ffmpeg) to
<output_dir>/visuals/. The satellite background is downloaded from Esri World
Imagery (--no-satellite to skip).
"""
import argparse
import json
import shutil
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from pyproj import Transformer

from preprocessing.pneuma.preprocess import load_config

SURFACE, INK, INK_2, MUTED, FAINT = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3de"
BLUE = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SERIES = "#2a78d6"
ARMS = ["Schlossstraße", "Bismarckstraße E", "Bismarckstraße W", "Rehmannstraße"]
TAIL_S, FPS = 2.0, 25


def chart(count, minutes, nodes, recording, window, bin_s, path):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True, sharey=True, facecolor=SURFACE)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.1, hspace=0.35, wspace=0.08)
    for col, arm in enumerate(ARMS):
        for row, way in enumerate(["inbound", "outbound"]):
            ax = axes[row, col]
            k = int(nodes.index[nodes.name == f"{arm} {way}"][0])
            ax.set_facecolor(SURFACE)
            if window:
                ax.axvspan(window[0] / 60, window[1] / 60, color=FAINT, zorder=0)
            ax.plot(minutes, count[:, k], color=SERIES, lw=1.2)
            ax.grid(axis="y", color=FAINT, lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_title(f"{k}: {arm} {way}  (mean {count[:, k].mean():.2f}, "
                         f"{nodes.observed_length_m[k]:.0f} m)", loc="left", fontsize=9, color=INK)
            if col == 0:
                ax.set_ylabel("vehicles")
            if row == 1:
                ax.set_xlabel("minutes into recording")
    fig.text(0.05, 0.965, f"inD location 2, {recording}: average vehicle count per segment ({bin_s:g} s bins)",
             fontsize=13, color=INK, va="top")
    fig.text(0.05, 0.92, "Time-weighted number of cars and trucks on the segment's observed stretch."
             + (" Grey band: the part shown in the video." if window else ""), fontsize=9, color=INK_2, va="top")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def video(config, count, piece, recording, start, seconds, bin_s, satellite, path):
    crs = config["area"]["metric_crs"]
    hz = config["sampling"]["matching_hz"]
    d = np.load(Path(config["paths"]["interim_dir"]) / f"{recording}_{hz}hz.npz")
    vehicle = ~np.isin(d["type_names"][d["type"]], config["sampling"]["exclude_types"])
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(d["lon"], d["lat"])
    track, time = d["track"], d["time"]
    limit = config["sampling"]["parked_max_displacement_m"]
    moved = {tr: np.hypot(x[track == tr] - x[track == tr][0], y[track == tr] - y[track == tr][0]).max() >= limit
             for tr in np.unique(track[vehicle])}
    parked = vehicle & np.array([not moved.get(tr, True) for tr in track])
    seg = gpd.read_file(Path(config["paths"]["output_dir"]) / "segments.geojson").to_crs(crs)

    fig, ax = plt.subplots(figsize=(9.0, 7.6), facecolor=SURFACE)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02)
    cx_, cy_ = np.vstack([np.asarray(g.coords) for g in seg.geometry]).mean(0)
    half_x = 62
    half_y = half_x * 0.66
    ax.set_xlim(cx_ - half_x, cx_ + half_x)
    ax.set_ylim(cy_ - half_y, cy_ + half_y)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if satellite:
        try:
            import contextily as cx
            to_ll = Transformer.from_crs(crs, 4326, always_xy=True)
            img, ext = cx.bounds2img(*to_ll.transform(cx_ - half_x - 20, cy_ - half_y - 20),
                                     *to_ll.transform(cx_ + half_x + 20, cy_ + half_y + 20),
                                     zoom=19, source=cx.providers.Esri.WorldImagery, ll=True)
            back = Transformer.from_crs(3857, crs, always_xy=True)
            left, bottom = back.transform(ext[0], ext[2])
            right, top = back.transform(ext[1], ext[3])
            ax.imshow(img, extent=(left, right, bottom, top), zorder=0)
            ax.imshow(np.ones((2, 2, 3)), extent=(left, right, bottom, top), alpha=0.5, zorder=0.5)
            ax.text(0.995, 0.005, "Imagery © Esri World Imagery", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=7, color=INK_2, zorder=9)
        except Exception as error:  # offline or missing contextily
            print("  satellite background skipped:", error)
    norm = Normalize(0, 3)
    lines = [np.asarray(g.offset_curve(-2.5).coords) for g in seg.geometry]  # right of travel
    segments = LineCollection(lines, linewidths=9, alpha=0.85, capstyle="butt", zorder=2)
    ax.add_collection(segments)
    labels = []
    for k, line in enumerate(lines):
        a, b = line[-2], line[-1]
        ax.annotate("", xy=b, xytext=a + (b - a) * 0.01, zorder=3,
                    arrowprops={"arrowstyle": "-|>", "color": INK_2, "lw": 0, "mutation_scale": 14})
        mid = seg.geometry.values[k].offset_curve(-9).interpolate(0.5, normalized=True)
        labels.append(ax.text(mid.x, mid.y, "", fontsize=8.5, color=INK, ha="center", va="center", zorder=7,
                              bbox={"boxstyle": "round,pad=0.2", "fc": SURFACE, "ec": MUTED, "lw": 0.6}))
    shown = parked & (time >= start) & (time <= start + seconds)
    ax.scatter(x[shown], y[shown], marker="s", s=20, color=MUTED, edgecolors=SURFACE, linewidths=0.4, zorder=4)
    tails = LineCollection([], colors=INK, linewidths=1.6, alpha=0.7, zorder=5)
    ax.add_collection(tails)
    heads = ax.scatter([], [], s=38, color=INK, edgecolors=SURFACE, linewidths=0.8, zorder=6)
    bar = fig.colorbar(ScalarMappable(norm, BLUE), ax=ax, orientation="horizontal", fraction=0.035,
                       pad=0.01, aspect=40)
    bar.set_label(f"average vehicle count on the segment, current {bin_s:g} s bin", fontsize=8.5, color=INK_2)
    bar.outline.set_visible(False)
    title = fig.text(0.01, 0.965, "", fontsize=12, color=INK, va="top")
    fig.text(0.01, 0.93, "Black: moving cars/trucks (2 s tails); grey: parked. Segment colour and label "
             f"(node: count) = the dataset value for the current {bin_s:g} s bin.", fontsize=8.5,
             color=INK_2, va="top")
    moving = np.flatnonzero(vehicle & ~parked & (time >= start - TAIL_S) & (time <= start + seconds))
    speedup = FPS / hz

    def draw(now):
        k = min(int((now - piece["t_start_s"]) // bin_s), len(count) - 1)
        segments.set_color(BLUE(norm(count[k])))
        for node, label in enumerate(labels):
            label.set_text(f"{node}: {count[k, node]:.1f}")
        m = moving[(time[moving] > now - TAIL_S) & (time[moving] <= now + 1e-6)]
        paths, hx, hy = [], [], []
        for tr in np.unique(track[m]):
            idx = m[track[m] == tr]
            idx = idx[np.argsort(time[idx])]
            paths.append(np.column_stack([x[idx], y[idx]]))
            if now - time[idx[-1]] < 1.0 / hz + 0.01:  # sampled within the last 5 Hz step
                hx.append(x[idx[-1]])
                hy.append(y[idx[-1]])
        tails.set_segments(paths)
        heads.set_offsets(np.column_stack([hx, hy]) if hx else np.empty((0, 2)))
        title.set_text(f"{recording}, t = {now:6.1f} s, bin {k}  ·  {speedup:g}x speed")

    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "22"])
    with writer.saving(fig, str(path), dpi=100):
        for now in np.arange(start, start + seconds, 1.0 / hz):
            draw(now)
            writer.grab_frame()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/ind/config.yaml")
    parser.add_argument("--recording", default="ind21")
    parser.add_argument("--start", type=float, default=1040.0, help="video start, seconds into the recording")
    parser.add_argument("--seconds", type=float, default=180.0, help="video length in recording seconds")
    parser.add_argument("--no-satellite", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    out_dir = Path(config["paths"]["output_dir"])
    meta = json.loads((out_dir / "metadata.json").read_text())
    bin_s = float(meta["bin_seconds"])
    piece = next(b for b in meta["recording_boundaries"] if b["recording"] == args.recording)
    count = np.load(out_dir / "traffic.npz")["traffic"][piece["start"]:piece["end"], :, 0]
    nodes = pd.read_csv(out_dir / "nodes.csv")
    minutes = (piece["t_start_s"] + np.arange(len(count)) * bin_s) / 60
    visuals = out_dir / "visuals"
    visuals.mkdir(exist_ok=True)
    has_ffmpeg = shutil.which("ffmpeg") is not None
    window = (args.start, args.start + args.seconds) if has_ffmpeg else None
    chart(count, minutes, nodes, args.recording, window, bin_s, visuals / f"counts_{args.recording}.png")
    print(f"wrote {visuals / f'counts_{args.recording}.png'}")
    if not has_ffmpeg:
        print("ffmpeg not found: video skipped")
        return
    video(config, count, piece, args.recording, args.start, args.seconds, bin_s, not args.no_satellite,
          visuals / f"counts_{args.recording}.mp4")
    print(f"wrote {visuals / f'counts_{args.recording}.mp4'}")


if __name__ == "__main__":
    main()
