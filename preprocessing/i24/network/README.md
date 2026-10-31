# Frozen road network (I-24 MOTION)

The I-24 pipeline assigns trajectories to this exact network, so it is
committed. `edge_id` values, segment selection and every output depend on it.

| File | Contents |
|---|---|
| `edges.geojson` | 71 directed segments: westbound `WB 01`–`33`, eastbound `EB 01`–`27` (in the direction of travel) and 11 ramps; ramps span their designated area, `ramp` names the row of `ramp_areas.csv` |
| `ramp_areas.csv` | all 13 ramps of the I-24 MOTION landmark layer: landmark start / end, the OSM part within the cameras' reach (`osm_from`/`osm_to`), the ramp itself after extension (`ramp_from`/`ramp_to`), the designated area (`area_from`/`area_to`), the junction milepost and whether it lies inside camera coverage (`kept`); mileposts |
| `osm_motorway_links.geojson` | the 61 OpenStreetMap `motorway_link` ways around the testbed, downloaded 2026-10-30 (© OpenStreetMap contributors, ODbL) |

## Coordinates: road coordinates, not geography

I-24 MOTION publishes positions in road coordinates only: `x` along the
freeway in feet (x / 5280 = mile marker) and `y` across it (|y| = distance
from the median). The geometry here lives on a local plane, X = (x − 300000 ft)
and Y = y in metres, written as the lon/lat of a transverse Mercator
projection centred on (0°, 0°) so the shared pipeline can read it. **These
lon/lat are not real positions.** Use `from_mi` / `to_mi` instead, or convert
back with the `metric_crs` in `config.yaml`.

## Provenance

`python -m preprocessing.i24.build_network` writes both files, byte-identical
to the committed ones, from the raw I-24 MOTION auxiliary layers
(`data/raw/i24/auxiliary_information/`, SHA-256 checked), the OSM extract and
the cached 1 Hz tracks of all ten days.

- **Mainline**, per direction: a straight line at the median lateral
  position of the four through lanes, from where the direction's flow first
  reaches half its median level (50 m bins) to where it last does:
  westbound mile 62.790 → 58.657, eastbound 59.372 → 62.790.
- **Ramp itself**: the OSM ramp points 18–38 m from the median on the ramp's
  side (OSM placed in road coordinates by projection on the
  `mile_marker_layer` centreline), the run attached to the ramp's landmarks.
  Extended away from the junction, towards the interchange's cross street,
  through contiguous 10 m cells with ≥ 5× the traffic beyond the through
  lanes next to ramp-free mainline and ≥ 25% of the ramp's own (only WB Old
  Hickory off, by 100 m).
- **Designated area**: the landmark start–end range together with the ramp
  itself. **Junction**: the ramp itself's end next to the mainline
  (downstream end for an on-ramp, upstream end for an off-ramp).
- **Segments**: each mainline part between junctions is cut into equal pieces
  of about 200 m (139–286 m). A ramp edge spans its designated area and
  shares its junction node with the mainline.

| Ramp | Landmarks (mi) | Ramp itself (mi) | Designated area (mi) | Junction (mi) | In the network |
|---|---|---|---|---|---|
| WB off-ramp Old Hickory Blvd | 62.69 – 62.75 | 62.551 – 62.703 | 62.551 – 62.750 | 62.703 | yes |
| WB on-ramp Old Hickory Blvd | 62.29 – 61.51 | 62.287 – 62.474 | 61.510 – 62.474 | 62.287 | yes |
| WB off-ramp Hickory Hollow Pkwy | 60.52 – 60.21 | 60.176 – 60.241 | 60.176 – 60.520 | 60.241 | yes |
| WB on-ramp Hickory Hollow Pkwy | 59.89 | 59.890 – 59.931 | 59.890 – 59.931 | 59.890 | yes |
| WB off-ramp Bell Rd | 59.54 | 59.491 – 59.542 | 59.491 – 59.542 | 59.542 | yes |
| WB on-ramp Bell Rd | 59.28 – 59.09 | 59.289 – 59.329 | 59.090 – 59.329 | 59.289 | yes |
| EB on-ramp Old Hickory Blvd | 62.86 – 63.07 | 62.670 – 62.907 | 62.670 – 63.070 | 62.907 | no (junction outside camera coverage) |
| EB off-ramp Old Hickory Blvd | 61.95 – 62.33 | 62.316 – 62.436 | 61.950 – 62.436 | 62.316 | yes |
| EB on-ramp Hickory Hollow Pkwy | 60.43 – 60.70 | 60.352 – 60.469 | 60.352 – 60.700 | 60.469 | yes |
| EB off-ramp Hickory Hollow Pkwy (B) | 60.19 | 60.189 – 60.233 | 60.189 – 60.233 | 60.189 | yes |
| EB off-ramp Hickory Hollow Pkwy (A) | 59.83 – 59.86 | 59.848 – 59.938 | 59.830 – 59.938 | 59.848 | yes |
| EB on-ramp Bell Rd | 59.65 | 59.470 – 59.670 | 59.470 – 59.670 | 59.670 | yes |
| EB off-ramp Bell Rd | 59.12 – 59.27 | 59.274 – 59.315 | 59.120 – 59.315 | 59.274 | no (junction outside camera coverage) |

## Fields

| Field | Meaning |
|---|---|
| `edge_id` | row index, the edge id used everywhere in the pipeline and in `nodes.csv` |
| `name` | `WB NN` / `EB NN` (01 = most upstream) or the ramp |
| `highway` | `WB_main`, `EB_main`, `WB_ramp`, `EB_ramp` |
| `direction` | `WB` or `EB` |
| `u`, `v`, `key` | start and end node; a ramp shares its junction node with the mainline |
| `from_mi`, `to_mi` | mile markers in the direction of travel |
| `section` | mainline part between two junctions (camera-gap reference), or the ramp |
