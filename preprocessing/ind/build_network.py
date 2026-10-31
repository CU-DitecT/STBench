"""inD location 2 road network: 8 directed approach segments, one inbound and
one outbound per arm (Schlossstraße, Bismarckstraße E, Bismarckstraße W,
Rehmannstraße).

    python -m preprocessing.ind.build_network                 # edges_osm.geojson -> edges.geojson
    python -m preprocessing.ind.build_network --fetch <dir>   # fresh OSM snapshot, for comparison

OSM models the junction as two nodes 9 m apart (Bismarckstraße W joins at the
second one). Their two connector edges are dropped and the nodes merged, so
every inbound arm leads directly to every outbound arm. The committed
network/edges.geojson is the output of the first command; the OSM snapshot it
starts from is network/edges_osm.geojson.
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np

from preprocessing.pneuma.geo_io import write_geojson

NETWORK = Path(__file__).parent / "network"
BBOX = (6.101151, 50.767648, 6.103397, 50.769123)  # west, south, east, north: all trajectories + 0.0005 deg
JUNCTION = 61274242     # the junction node that is kept
SECOND_NODE = 13373023737  # merged into JUNCTION; Bismarckstraße W attaches here


def approaches(osm):
    pair = [JUNCTION, SECOND_NODE]
    connectors = osm[osm.u.isin(pair) & osm.v.isin(pair)]
    edges = osm.drop(index=connectors.index).copy()
    edges["osm_edge_id"] = edges.edge_id
    west = ((edges.u == SECOND_NODE) | (edges.v == SECOND_NODE)).values
    edges["u"] = edges.u.replace({SECOND_NODE: JUNCTION})
    edges["v"] = edges.v.replace({SECOND_NODE: JUNCTION})
    road = edges["name"].astype(str).values
    bismarck = road == "Bismarckstraße"
    road = np.where(bismarck & west, "Bismarckstraße W", np.where(bismarck, "Bismarckstraße E", road))
    edges["arm"] = [f"{r} {'inbound' if v == JUNCTION else 'outbound'}" for r, v in zip(road, edges.v)]
    edges["osm_name"] = edges["name"]
    edges["name"] = edges["arm"]
    edges = edges.reset_index(drop=True)
    edges["edge_id"] = np.arange(len(edges))
    return edges, connectors


def fetch(out):
    """Download the OSM drive network of BBOX (osmnx) in the edges_osm format."""
    import osmnx as ox
    graph = ox.graph.graph_from_bbox(BBOX, network_type="drive", truncate_by_edge=True)
    nodes, edges = ox.graph_to_gdfs(graph)
    edges = edges[edges["geometry"].notnull()].reset_index()
    for frame in (edges, nodes):
        for column in frame.columns:
            if column != "geometry" and frame[column].map(lambda v: isinstance(v, list)).any():
                frame[column] = frame[column].map(lambda v: str(v) if isinstance(v, list) else v)
    edges.insert(0, "edge_id", np.arange(len(edges)))
    out.mkdir(parents=True, exist_ok=True)
    write_geojson(edges, out / "edges_osm.geojson", "edges")
    write_geojson(nodes, out / "intersections.geojson", "intersections")
    print(f"wrote {len(edges)} edges, {len(nodes)} intersections to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fetch", type=Path, metavar="DIR",
                        help="download a fresh OSM snapshot to DIR instead (changes the outputs)")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.fetch)
        return
    edges, connectors = approaches(gpd.read_file(NETWORK / "edges_osm.geojson"))
    write_geojson(edges, NETWORK / "edges.geojson", "edges")
    print(f"dropped connectors {connectors.edge_id.tolist()}; {len(edges)} approach segments:")
    print(edges[["edge_id", "osm_edge_id", "name", "u", "v"]].to_string(index=False))


if __name__ == "__main__":
    main()
