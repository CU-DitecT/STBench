# Frozen road network (NGSIM US-101)

The NGSIM pipeline matches trajectories to this exact network, so it is
committed. `edge_id` values, segment selection and every output depend on it.

| File | Contents |
|---|---|
| `edges.geojson` | 23 directed segments: `mainline 01`–`21` in the direction of travel, `on-ramp (Ventura Blvd)`, `off-ramp (Cahuenga Blvd)` |

## Provenance

Derived from the trajectories themselves by
`python -m preprocessing.ngsim.build_network` (the output is byte-identical
to this file). OpenStreetMap was not used: its ramps join the freeway 80–100 m
from where the lanes actually merge and split in the data.

- **Centreline:** the middle lane (lane 3). First a cubic fit, then medians
  of lane-3 positions in 5 m steps along it, smoothed over 25 m. Lane-3
  vehicles are a median 0.19 m from it.
- **Positions along the road** (`from_m`, `to_m`) are distances along this
  centreline, computed from the Global (state plane) coordinates.
  `Local_Y` is not used: it is shifted by +8, −4 and −2.5 m in the three
  15-minute files.
- **Merge at 200.9 m and diverge at 412.8 m:** the median positions where
  vehicles' lane code turns 7 → 6 (on-ramp → auxiliary lane) and 6 → 8
  (auxiliary lane → off-ramp). All of those changes fall within 2 m of them.
- **Mainline:** from 25.2 m to 658.9 m (0.5–99.5th percentile of mainline
  positions), cut at the merge and the diverge. The three parts get 6, 7 and
  8 equal pieces (29.3, 30.3 and 30.8 m), with the 21 pieces shared out in
  proportion to the parts' lengths.
- **Ramps:** the on-ramp follows lane 7 from 143.5 m to the merge break; the
  off-ramp follows lane 8 from the diverge break to 473.3 m.

## Fields

| Field | Meaning |
|---|---|
| `edge_id` | row index, the edge id used everywhere in the pipeline and in `nodes.csv` |
| `name` | `mainline NN` (01 = most upstream) or the ramp |
| `highway` | `motorway` (mainline, matched by lanes 1–6) or `motorway_link` (ramps, lanes 7–8) |
| `u`, `v`, `key` | start and end node; mainline nodes 0–21 in order, 22 = on-ramp start, 23 = off-ramp end |
| `from_m`, `to_m` | position along the centreline |

Coordinates are WGS84 (EPSG:4326), converted from California state plane
zone 5 (EPSG:2229, US feet), in which NGSIM's Global coordinates are given.
