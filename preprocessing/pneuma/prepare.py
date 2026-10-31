"""Raw pNEUMA CSVs -> downsampled trajectory arrays.

Each raw row is one vehicle: "track_id; type; traveled_d; avg_speed;" followed
by repeated "lat; lon; speed; lon_acc; lat_acc; time" groups at 25 Hz. Every
track is downsampled to 1 Hz (drift and coverage checks, plots) and 5 Hz (map
matching), keeping each track's last sample.
"""
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

COLUMN = "track_id; type; traveled_d; avg_speed; lat; lon; speed; lon_acc; lat_acc; time"
TYPES = ["Car", "Taxi", "Motorcycle", "Medium Vehicle", "Heavy Vehicle", "Bus", "Bicycle", "Pedestrian"]
RAW_HZ = 25
STEPS = {1: 25, 5: 5}  # output Hz -> keep every n-th raw sample


def read_checksums(path):
    """{file name: sha256} from a sha256sum-style file."""
    pairs = (line.split() for line in Path(path).read_text().splitlines() if line.strip())
    return {name: digest for digest, name in pairs}


def _sha256(path, block=1 << 24):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def check_raw(raw_dir, checksums, verify_hash=True, workers=6):
    """Fail loudly if a recording is missing or differs from the reference data."""
    missing = [name for name in checksums if not (raw_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} raw recordings missing from {raw_dir}: {missing}")
    if not verify_hash:
        return
    names = sorted(checksums)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        digests = dict(zip(names, pool.map(_sha256, [raw_dir / n for n in names])))
    wrong = [name for name in names if digests[name] != checksums[name]]
    if wrong:
        raise ValueError(f"raw recordings differ from the reference checksums: {wrong}")


def interim_path(interim_dir, recording, hz):
    return Path(interim_dir) / f"{recording}_{hz}hz.npz"


def downsample(csv_path, interim_dir):
    """Write <recording>_1hz.npz and _5hz.npz unless they already exist."""
    csv_path, interim_dir = Path(csv_path), Path(interim_dir)
    todo = [hz for hz in STEPS if not interim_path(interim_dir, csv_path.stem, hz).exists()]
    if not todo:
        return f"{csv_path.stem}: cached"
    frame = pd.read_csv(csv_path)
    columns = {hz: {name: [] for name in ("track", "type", "lat", "lon", "speed", "time")}
               for hz in todo}
    full_points = 0
    for raw in frame[COLUMN]:
        parts = raw.split("; ")
        values = np.asarray([p for p in parts[4:] if p.strip()], dtype=float)
        trajectory = values[: values.size // 6 * 6].reshape(-1, 6)
        full_points += len(trajectory)
        for hz in todo:
            step = STEPS[hz]
            sample = trajectory[::step]
            if len(trajectory) and (len(trajectory) - 1) % step:
                sample = np.vstack([sample, trajectory[-1:]])  # keep each track's end
            c = columns[hz]
            c["track"].append(np.full(len(sample), int(parts[0]), dtype=np.int32))
            c["type"].append(np.full(len(sample), TYPES.index(parts[1]), dtype=np.int8))
            for index, name in enumerate(("lat", "lon", "speed")):
                c[name].append(sample[:, index])
            c["time"].append(sample[:, 5])
    interim_dir.mkdir(parents=True, exist_ok=True)
    for hz in todo:
        arrays = {name: np.concatenate(parts) for name, parts in columns[hz].items()}
        np.savez_compressed(interim_path(interim_dir, csv_path.stem, hz), **arrays,
                            full_points=full_points, type_names=np.array(TYPES))
    return f"{csv_path.stem}: {len(frame):,} tracks, {full_points:,} points"


def prepare_all(raw_dir, interim_dir, recordings, workers=6):
    paths = [Path(raw_dir) / f"{name}.csv" for name in recordings]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(downsample, paths, [interim_dir] * len(paths)):
            print(f"  {line}", flush=True)
