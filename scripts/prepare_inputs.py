"""Model inputs derived from the preprocessing outputs; run once after preprocessing.

Usage: python scripts/prepare_inputs.py [<processed_root>]   (default data/processed)

For every dataset folder with nodes.csv and adjacency.csv it writes
- spatial_embedding.txt: node2vec embedding of the graph, used by GMAN (seed 0);
- i24/node_coordinates.csv: segment midpoints on the network's local plane,
  used by PatchSTG's spatial partition (I-24 MOTION has no geographic
  coordinates; the other datasets give lat/lon in nodes.csv).
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gnn_eval.node2vec import spatial_embedding  # noqa: E402


def midpoint(line: list[list[float]]) -> tuple[float, float]:
    """Point halfway along a polyline (planar length)."""
    lengths = [math.dist(a, b) for a, b in zip(line[:-1], line[1:])]
    half, walked = sum(lengths) / 2, 0.0
    for (a, b), length in zip(zip(line[:-1], line[1:]), lengths):
        if walked + length >= half:
            t = (half - walked) / length if length else 0.0
            return a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        walked += length
    return tuple(line[-1])


def i24_coordinates(folder: Path) -> None:
    network = json.loads((ROOT / "preprocessing/i24/network/edges.geojson").read_text())
    middle = {f["properties"]["edge_id"]: midpoint(f["geometry"]["coordinates"])
              for f in network["features"]}
    with (folder / "nodes.csv").open(newline="") as stream:
        nodes = list(csv.DictReader(stream))
    with (folder / "node_coordinates.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["node_id", "name", "lon", "lat"])
        for node in nodes:
            x, y = middle[int(node["edge_id"])]
            writer.writerow([node["node_id"], node["name"], f"{x:.9f}", f"{y:.9f}"])
    print(f"wrote {folder / 'node_coordinates.csv'}")


processed = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "processed"
folders = sorted(f for f in processed.iterdir() if (f / "adjacency.csv").exists() and (f / "nodes.csv").exists())
if not folders:
    sys.exit(f"no processed datasets in {processed}; run the preprocessing pipelines first")
for folder in folders:
    with (folder / "nodes.csv").open(newline="") as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    print(f"wrote {spatial_embedding(folder / 'adjacency.csv', count, folder / 'spatial_embedding.txt', seed=0)}")
    if folder.name == "i24":
        i24_coordinates(folder)
