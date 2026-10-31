"""Re-download the drive network for the study bbox from OpenStreetMap.

    python -m preprocessing.pneuma.fetch_network --out data/interim/pneuma/network_fresh

NOT needed to reproduce the dataset: network/edges.geojson is the frozen
reference snapshot. OSM changes over time, so a fresh download generally
changes the edge list and ids, and therefore the outputs. Requires osmnx.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from .geo_io import write_geojson


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/pneuma/config.yaml")
    parser.add_argument("--out", required=True, help="directory for edges/intersections.geojson")
    args = parser.parse_args()
    import osmnx as ox

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    graph = ox.graph.graph_from_bbox(tuple(config["area"]["bbox"]), network_type="drive")
    nodes, edges = ox.graph_to_gdfs(graph)
    edges = edges[edges["geometry"].notnull()].reset_index()
    for frame in (edges, nodes):
        for column in frame.columns:
            if column != "geometry" and frame[column].map(lambda v: isinstance(v, list)).any():
                frame[column] = frame[column].map(lambda v: str(v) if isinstance(v, list) else v)
    edges.insert(0, "edge_id", np.arange(len(edges)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_geojson(edges, out / "edges.geojson", "edges")
    write_geojson(nodes, out / "intersections.geojson", "intersections")
    print(f"{len(edges)} edges, {len(nodes)} intersections -> {out}")


if __name__ == "__main__":
    main()
