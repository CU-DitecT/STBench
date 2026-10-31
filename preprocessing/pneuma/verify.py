"""Check that a generated dataset matches the reference outputs exactly.

    python -m preprocessing.pneuma.verify [--config ...] [--write]

Digests cover the traffic tensor and observed mask (raw float32 / bool bytes),
nodes.csv, adjacency.csv and the recording/piece boundaries. --write records
the current outputs as the new reference (only after an intended change).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def digests(output_dir):
    output_dir = Path(output_dir)
    data = np.load(output_dir / "traffic.npz")
    traffic, mask = data["traffic"], data["observed_mask"]
    metadata = json.loads((output_dir / "metadata.json").read_text())
    sha = lambda b: hashlib.sha256(b).hexdigest()
    return {
        "traffic_shape": list(traffic.shape),
        "traffic_sha256": sha(np.ascontiguousarray(traffic, dtype="<f4").tobytes()),
        "observed_mask_sha256": sha(np.ascontiguousarray(mask, dtype=bool).tobytes()),
        "nodes_csv_sha256": sha((output_dir / "nodes.csv").read_bytes()),
        "adjacency_csv_sha256": sha((output_dir / "adjacency.csv").read_bytes()),
        "recording_boundaries_sha256": sha(json.dumps(metadata["recording_boundaries"],
                                                      sort_keys=True).encode()),
        "pieces": len(metadata["recording_boundaries"]),
        "speed_nan_share": round(float(np.isnan(traffic[..., 2]).mean()), 6),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/pneuma/config.yaml")
    parser.add_argument("--output-dir", help="defaults to paths.output_dir in the config")
    parser.add_argument("--write", action="store_true", help="record current outputs as reference")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output_dir = args.output_dir or config["paths"]["output_dir"]
    expected_path = Path(config["paths"]["expected_outputs"])
    actual = digests(output_dir)
    if args.write:
        expected_path.write_text(json.dumps(actual, indent=2) + "\n")
        print(f"wrote {expected_path}")
        return
    expected = json.loads(expected_path.read_text())
    failed = [key for key in expected if expected[key] != actual.get(key)]
    for key in expected:
        print(f"  {'OK  ' if key not in failed else 'DIFF'} {key}: {actual.get(key)}")
    if failed:
        raise SystemExit(f"{len(failed)} output(s) differ from the reference: {failed}")
    print("outputs match the reference exactly")


if __name__ == "__main__":
    main()
