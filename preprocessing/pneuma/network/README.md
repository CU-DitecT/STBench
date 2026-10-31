# Frozen road network (OpenStreetMap snapshot)

The pNEUMA pipeline matches trajectories to this exact network, so it is
committed instead of being downloaded on each run. **Do not regenerate it** if
you want to reproduce the published dataset: `edge_id` values, segment
selection and every output depend on it.

| File | Contents |
|---|---|
| `edges.geojson` | 923 directed road edges (`network_type="drive"`), one feature per line |
| `intersections.geojson` | 516 intersections (OSM nodes) |

## Provenance

- Built with osmnx 2.0.7: `ox.graph.graph_from_bbox((23.723, 37.975, 23.739, 37.993), network_type="drive")`, the study-area bbox, which contains every pNEUMA trajectory point.
- OSM data as served by the Overpass API with `timestamp_osm_base` 2026-01-20T15:17:05Z.
- `edges = ox.graph_to_gdfs(G)[1]`, keeping edges with a geometry, `reset_index()`.

## Fields (edges)

| Field | Meaning |
|---|---|
| `edge_id` | row index, the edge id used everywhere in the pipeline and in `nodes.csv` |
| `u`, `v`, `key` | OSM start node, end node, parallel-edge key; two-way streets appear twice (u→v and v→u) |
| `osmid`, `highway`, `name`, `lanes`, `maxspeed`, `width`, `ref` | OSM tags; multi-valued tags are stored as text such as `"['Σόλωνος', 'Καποδιστρίου']"` |
| `oneway`, `reversed` | osmnx direction flags |
| `length` | osmnx geodesic length in metres (reference only; the pipeline measures lengths in EPSG:2100) |

Coordinates are WGS84 (EPSG:4326), written with round-trip-exact precision.
To look at a fresh download for comparison, use
`python -m preprocessing.pneuma.fetch_network --out <dir>`.

## Licence

© OpenStreetMap contributors. The network data is available under the
[Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/).
