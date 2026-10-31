# Frozen road network (inD location 2)

The inD pipeline matches trajectories to this exact network, so it is committed
instead of being downloaded on each run. **Do not regenerate it** if you want to
reproduce the published dataset: `edge_id` values, segment selection and every
output depend on it.

| File | Contents |
|---|---|
| `edges.geojson` | **the network used**: 8 directed approach segments, inbound and outbound for each of the 4 arms |
| `edges_osm.geojson` | the OpenStreetMap snapshot it is derived from: 10 directed edges |
| `intersections.geojson` | the 6 OSM nodes of the snapshot |

## Provenance

- `edges_osm.geojson`: osmnx 2.0.7, `ox.graph.graph_from_bbox((6.101151, 50.767648, 6.103397, 50.769123), network_type="drive", truncate_by_edge=True)`. The bbox is the 0.01–99.99th percentile of all trajectory points of recordings 18–29, plus 0.0005°. OSM data as served by the Overpass API with `timestamp_osm_base` 2026-10-28T18:18:36Z. Edges come from `ox.graph_to_gdfs(G)[1]`, keeping edges with a geometry, `reset_index()`.
- `edges.geojson` = `python -m preprocessing.ind.build_network`. OSM models the junction as two nodes 9 m apart (61274242 and 13373023737, where Bismarckstraße W joins). The two connector edges between them (OSM edges 4 and 8) are dropped and the nodes merged into 61274242, so every inbound arm leads directly to every outbound arm.

## Fields (`edges.geojson`)

| Field | Meaning |
|---|---|
| `edge_id` | row index, the edge id used everywhere in the pipeline and in `nodes.csv` |
| `name` | arm and direction, e.g. `Bismarckstraße W inbound` (inbound = towards the junction) |
| `u`, `v`, `key` | OSM start and end node (after the merge), parallel-edge key |
| `osm_edge_id` | row of the same edge in `edges_osm.geojson` |
| `osm_name`, `osmid`, `highway`, `lanes`, `maxspeed`, `width` | OSM tags |
| `oneway`, `reversed` | osmnx direction flags |
| `length` | osmnx geodesic length in metres (reference only; the pipeline measures lengths in EPSG:25832) |
| `arm` | same as `name` |

Coordinates are WGS84 (EPSG:4326), written with round-trip-exact precision.
To look at a fresh download for comparison, use
`python -m preprocessing.ind.build_network --fetch <dir>`.

## Licence

© OpenStreetMap contributors. The network data is available under the
[Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/).
