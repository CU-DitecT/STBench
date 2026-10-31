"""Raw NGSIM table -> one continuous US-101 recording in the pNEUMA interim format.

The input is the NGSIM "Vehicle Trajectories and Supporting Data" table from
data.transportation.gov (dataset 8ect-6jqj), either the whole table or only the
rows with Location = us-101. The US-101 part repeats 704,000 of its rows
exactly; the copies are dropped. Vehicle ids restart in each of the three
15-minute files, so a new track starts at an id change or a gap of more than
1 s. Positions (California state plane, feet) become lon/lat, and every track
is downsampled from 10 Hz to 1 Hz (coverage check, plots) and 5 Hz (map
matching), keeping each track's last sample.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

COLUMNS = ["Vehicle_ID", "Global_Time", "Global_X", "Global_Y", "Local_Y", "v_Class", "v_Vel", "Lane_ID"]
TYPES = ["Motorcycle", "Auto", "Truck"]  # v_Class 1, 2, 3
STEPS = {1: 10, 5: 2}                    # output Hz -> keep every n-th 10 Hz frame
STATE_PLANE = "EPSG:2229"                # NAD83 / California zone 5, US feet
RECORDING = "ngsim101"
FT_S_TO_KMH = 1.09728


def load(raw_file):
    """US-101 rows, exact duplicate rows dropped, sorted by vehicle and time.
    Column names are matched case-insensitively (exports differ)."""
    header = pd.read_csv(raw_file, nrows=0).columns
    names = {c.lower(): c for c in header}
    frame = pd.read_csv(raw_file, usecols=[names[c.lower()] for c in COLUMNS + ["Location"]])
    frame = frame.rename(columns={names[c.lower()]: c for c in COLUMNS + ["Location"]})
    frame = frame[frame.Location.str.lower() == "us-101"].drop(columns="Location")
    rows = len(frame)
    key = ["Vehicle_ID", "Global_Time"]
    repeated = frame[frame.duplicated(key, keep=False)]
    if len(repeated.drop_duplicates()) != len(repeated.drop_duplicates(key)):
        raise ValueError("rows with the same vehicle and time differ: not exact duplicates")
    frame = frame.drop_duplicates(key).sort_values(key, kind="stable").reset_index(drop=True)
    return frame, rows


def content_digest(frame):
    """SHA-256 of the loaded trajectories (independent of file layout and row order)."""
    digest = hashlib.sha256()
    for column in COLUMNS:
        values = frame[column].to_numpy()
        kind = "<f8" if np.issubdtype(values.dtype, np.floating) else "<i8"
        digest.update(np.ascontiguousarray(values, dtype=kind).tobytes())
    return digest.hexdigest()


def interim_files(interim_dir):
    return [Path(interim_dir) / f"{RECORDING}_{hz}hz.npz" for hz in STEPS]


def downsample(frame, interim_dir):
    """Write ngsim101_1hz.npz and _5hz.npz; returns a one-line summary."""
    gap = np.diff(frame.Global_Time.values) > 1000
    new = np.r_[True, (np.diff(frame.Vehicle_ID.values) != 0) | gap]
    track = np.cumsum(new).astype(np.int32)
    t0 = int(frame.Global_Time.min())
    time = (frame.Global_Time.values - t0) / 1000.0
    lon, lat = Transformer.from_crs(STATE_PLANE, 4326, always_xy=True).transform(
        frame.Global_X.values, frame.Global_Y.values)
    speed = frame.v_Vel.values * FT_S_TO_KMH
    kind = (frame.v_Class.values - 1).astype(np.int8)
    lane = frame.Lane_ID.values.astype(np.int8)  # 1-5 mainline, 6 auxiliary, 7 on-ramp, 8 off-ramp
    starts = np.r_[0, np.flatnonzero(np.diff(track)) + 1]
    stops = np.r_[starts[1:], len(track)]
    Path(interim_dir).mkdir(parents=True, exist_ok=True)
    for (hz, step), path in zip(STEPS.items(), interim_files(interim_dir)):
        keep = np.zeros(len(track), dtype=bool)
        for s, e in zip(starts, stops):
            keep[s:e:step] = True
            keep[e - 1] = True  # keep each track's end
        np.savez_compressed(path, track=track[keep], type=kind[keep], lat=lat[keep], lon=lon[keep],
                            speed=speed[keep], time=time[keep], lane=lane[keep], type_names=np.array(TYPES),
                            time_origin_ms=t0)
    return f"{RECORDING}: {len(starts):,} tracks, {len(frame):,} frames, {time.max() / 60:.1f} min"
