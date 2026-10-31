"""Raw I-24 MOTION trajectories (one zipped JSON array per day) -> per-day
arrays in the pNEUMA interim format.

The data come in road coordinates: x along the freeway and y across it, in
feet (x / 5280 = mile marker, |y| = distance from the median). They are
mapped to a local transverse Mercator plane in metres (X = (x - 300000 ft),
Y = y), and its lon/lat stand in for geographic coordinates so the shared
stages run unchanged. These lon/lat are NOT real positions.

Every trajectory is 25 Hz and is downsampled to 1 Hz (coverage check, plots)
and 5 Hz (map matching), keeping its last sample. Each sample gets a lane
group: direction (-1 westbound, +1 eastbound) x zone (1 = within
ramp_zone_m of the median: through and auxiliary lanes; 2 = beyond: ramps).
"""
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ijson
import numpy as np
from pyproj import Transformer

LOCAL = "+proj=tmerc +lat_0=0 +lon_0=0 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
X0_FT, FT = 300000.0, 0.3048
TYPES = ["sedan", "midsize", "van", "pickup", "semi", "truck"]  # coarse_vehicle_class 0-5
STEPS = {1: 25, 5: 5}  # output Hz -> keep every n-th 25 Hz sample
CENTRAL = timezone(timedelta(hours=-6))  # CST (the data are from November / December)


def to_lonlat(x_ft, y_ft):
    return Transformer.from_crs(LOCAL, 4326, always_xy=True).transform((np.asarray(x_ft) - X0_FT) * FT,
                                                                       np.asarray(y_ft) * FT)


def interim_files(interim_dir, name):
    return [Path(interim_dir) / f"{name}_{hz}hz.npz" for hz in STEPS]


def downsample(zip_path, name, interim_dir, ramp_zone_m):
    """Write <name>_1hz.npz and _5hz.npz unless they already exist."""
    if all(p.exists() for p in interim_files(interim_dir, name)):
        return f"{name}: cached"
    archive = zipfile.ZipFile(zip_path)
    stream = archive.open(archive.namelist()[0])
    cols = {hz: {k: [] for k in ("track", "type", "x", "y", "speed", "time", "lane")} for hz in STEPS}
    n_docs = n_points = 0
    for index, doc in enumerate(ijson.items(stream, "item", use_float=True)):
        t = np.asarray(doc["timestamp"])
        x = np.asarray(doc["x_position"])
        y = np.asarray(doc["y_position"])
        if len(t) < 2:
            continue
        n_docs += 1
        n_points += len(t)
        # speed from a centred difference at 25 Hz (ft/s -> km/h)
        lo = np.r_[0, np.arange(len(t) - 1)]
        hi = np.r_[np.arange(1, len(t)), len(t) - 1]
        dt = np.where(t[hi] - t[lo] > 0, t[hi] - t[lo], np.nan)
        speed = np.hypot(x[hi] - x[lo], y[hi] - y[lo]) / dt * FT * 3.6
        for hz, step in STEPS.items():
            k = np.r_[np.arange(0, len(t), step), [len(t) - 1] if (len(t) - 1) % step else []].astype(int)
            c = cols[hz]
            c["track"].append(np.full(len(k), index, dtype=np.int32))
            c["type"].append(np.full(len(k), max(int(doc["coarse_vehicle_class"]), 0), dtype=np.int8))
            zone = np.where(np.abs(y[k]) * FT <= ramp_zone_m, 1, 2)
            c["lane"].append((int(doc["direction"]) * zone).astype(np.int8))
            c["x"].append(x[k])
            c["y"].append(y[k])
            c["speed"].append(np.nan_to_num(speed[k]))
            c["time"].append(t[k])
    t_min = min(np.concatenate(cols[hz]["time"]).min() for hz in STEPS)
    day = datetime.fromtimestamp(t_min, CENTRAL).strftime("%Y%m%d")
    if name != f"i24_{day}":
        raise ValueError(f"{Path(zip_path).name} holds {day}, expected {name}")
    Path(interim_dir).mkdir(parents=True, exist_ok=True)
    for hz, path in zip(STEPS, interim_files(interim_dir, name)):
        a = {k: np.concatenate(v) for k, v in cols[hz].items()}
        lon, lat = to_lonlat(a["x"], a["y"])
        np.savez_compressed(path, track=a["track"], type=a["type"], lat=lat, lon=lon, speed=a["speed"],
                            time=a["time"] - t_min, lane=a["lane"], x_ft=a["x"], y_ft=a["y"], t0_epoch=t_min,
                            type_names=np.array(TYPES))
    start = datetime.fromtimestamp(t_min, CENTRAL)
    return f"{name}: {n_docs:,} trajectories, {n_points:,} points, from {start:%Y-%m-%d %H:%M} CST"


def prepare_all(raw_dir, interim_dir, recordings, ramp_zone_m, workers=3):
    """recordings: {recording name: zip file name}."""
    names = list(recordings)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(downsample, [Path(raw_dir) / recordings[n] for n in names], names,
                             [interim_dir] * len(names), [ramp_zone_m] * len(names)):
            print(f"  {line}", flush=True)
