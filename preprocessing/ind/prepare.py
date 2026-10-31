"""Raw inD recordings -> downsampled trajectory arrays in the pNEUMA interim format.

Each recording NN comes as NN_tracks.csv (25 Hz positions in a local frame),
NN_tracksMeta.csv (class per track) and NN_recordingMeta.csv (UTM origin, frame
rate, weekday, start hour). Positions are shifted to UTM 32N, converted to
lon/lat, and every track is downsampled to 1 Hz (drift check) and 5 Hz (map
matching), keeping each track's last sample.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

TYPES = ["car", "truck_bus", "pedestrian", "bicycle"]
STEPS = {1: 25, 5: 5}  # output Hz -> keep every n-th 25 Hz frame
UTM = "EPSG:25832"     # inD positions: local frame + UTM zone 32N origin (ETRS89)


def recording_ids(checksums):
    """Recording numbers listed in the checksum file (from NN_tracks.csv)."""
    return sorted(int(name[:2]) for name in checksums if name.endswith("_tracks.csv"))


def recording_name(rid):
    return f"ind{rid:02d}"


def recording_meta(raw_dir, rid):
    return pd.read_csv(Path(raw_dir) / f"{rid:02d}_recordingMeta.csv").iloc[0]


def downsample(raw_dir, interim_dir, rid):
    """Write ind<NN>_1hz.npz and _5hz.npz unless they already exist."""
    raw_dir, interim_dir = Path(raw_dir), Path(interim_dir)
    name = recording_name(rid)
    if all((interim_dir / f"{name}_{hz}hz.npz").exists() for hz in STEPS):
        return f"{name}: cached"
    meta = recording_meta(raw_dir, rid)
    tracks = pd.read_csv(raw_dir / f"{rid:02d}_tracks.csv",
                         usecols=["trackId", "frame", "xCenter", "yCenter", "xVelocity", "yVelocity"])
    classes = pd.read_csv(raw_dir / f"{rid:02d}_tracksMeta.csv").set_index("trackId")["class"]
    tracks = tracks.sort_values(["trackId", "frame"], kind="stable")
    lon, lat = Transformer.from_crs(UTM, 4326, always_xy=True).transform(
        tracks.xCenter.values + meta.xUtmOrigin, tracks.yCenter.values + meta.yUtmOrigin)
    speed = np.hypot(tracks.xVelocity.values, tracks.yVelocity.values) * 3.6
    time = tracks.frame.values / meta.frameRate
    track = tracks.trackId.values
    kind = np.array([TYPES.index(c) for c in classes.reindex(track).values], dtype=np.int8)
    starts = np.r_[0, np.flatnonzero(np.diff(track)) + 1]
    stops = np.r_[starts[1:], len(track)]
    interim_dir.mkdir(parents=True, exist_ok=True)
    for hz, step in STEPS.items():
        keep = np.zeros(len(track), dtype=bool)
        for s, e in zip(starts, stops):
            keep[s:e:step] = True
            keep[e - 1] = True  # keep each track's end
        np.savez_compressed(interim_dir / f"{name}_{hz}hz.npz", track=track[keep].astype(np.int32),
                            type=kind[keep], lat=lat[keep], lon=lon[keep], speed=speed[keep],
                            time=time[keep], type_names=np.array(TYPES))
    return f"{name}: {len(starts)} tracks, {len(track):,} frames, {meta.duration / 60:.1f} min"


def prepare_all(raw_dir, interim_dir, ids, workers=6):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(downsample, [raw_dir] * len(ids), [interim_dir] * len(ids), ids):
            print(f"  {line}", flush=True)
