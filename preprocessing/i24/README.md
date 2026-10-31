# I-24 MOTION → per-segment traffic dataset

This pipeline turns [I-24 MOTION](https://i24motion.org/) vehicle trajectories
(Interstate 24 near Nashville, both directions, mile markers 58.7–62.8;
ten weekday mornings, 21 November – 2 December 2022) into a road-segment
traffic dataset for spatio-temporal forecasting. Each segment gets three
features in 5 s bins:

| Feature | Definition (Edie, per segment and bin) | Unit |
|---|---|---|
| average vehicle count | total time vehicles spent on the observed part of the segment ÷ 5 s, **scaled to the full segment length** | vehicles |
| flow | total distance travelled on the observed part ÷ (observed length × 5 s) | veh/h |
| speed | total distance ÷ total time; **NaN when no vehicle is on the segment** | km/h |

Running it reproduces the reference dataset **exactly**. `verify.py` checks
that byte for byte.

| | |
|---|---|
| Tensor | `traffic` **(32529, 70, 3)**: time × segment × [count, flow, speed] |
| Recordings | 10 days, 06:00–10:00 CST (Black Friday 25 Nov: 06:00–17:00), split into 27 continuous pieces |
| Segments | 59 mainline segments of ~200 m (westbound `WB 01`–`33`, eastbound `EB 01`–`27` without `EB 12`) and 11 ramps (6 westbound, 5 eastbound), each counted only inside its designated area |
| Graph | 68 directed links (segment i → j when j follows i, also across a dropped segment) |
| Vehicles | all six classes: sedan, midsize, van, pickup, semi, truck (no motorcycles in the data) |

Bin size and sampling are chosen per dataset. The aggregation stages are
those of the [pNEUMA pipeline](../pneuma/README.md). Samples are assigned to
segments directly in road coordinates; ramp positions come from the I-24
MOTION ramp and landmark layer, checked against OpenStreetMap.

---

## 1. Setup

Same environment as pNEUMA: Python 3.10 with the pinned versions in
[`../requirements.txt`](../requirements.txt), plus `ijson`
(streams the JSON). Run every command **from the repository root**.

## 2. Raw data: where to put it

Get the ten daily trajectory files of the November 2022 I-24 MOTION release
from the I-24 MOTION project (i24motion.org); the file names below identify
them. Put them, unmodified and still zipped, in `data/raw/i24/` (55 GB):

```text
<repository root>/
├── data/
│   ├── raw/i24/                    ← you place the 10 zips here
│   │   ├── 637b023440527bf2daa5932f__post1.zip
│   │   ├── ...
│   │   └── 63898d48d430891009401330__post12.zip
│   │   └── auxiliary_information/  ← and the I-24 MOTION auxiliary layers:
│   │       ├── mile_marker_layer.csv
│   │       └── ramp_and_landmark_layer.csv
│   ├── interim/i24/                ← created: caches (~30 GB)
│   └── processed/i24/              ← created: the dataset
└── preprocessing/i24/              ← this folder
```

`config.yaml` maps each file to its day; `raw_checksums.sha256` lists their
SHA-256, and the pipeline refuses to run if a file is missing or different.
The two auxiliary layers come with the release (`auxiliary_information.zip`);
only `build_network` reads them, and it checks their SHA-256 too.
`data/` is in `.gitignore`.

## 3. Run

```bash
python -m preprocessing.i24.preprocess        # full pipeline
python -m preprocessing.i24.verify            # compare with the reference digests
python -m preprocessing.i24.visualize         # optional: layout and speed figures for one day
```

Measured on the reference machine (32 cores, 60 GB RAM): a clean run from
the zips takes about 35 minutes with 2 workers and reproduces
`expected_outputs.json` exactly; a rerun with cached tracks takes about
15 minutes with 3. One process can need up to ~30 GB (Black Friday, the
11-hour day), so lower `workers` in `config.yaml` on smaller machines. Downsampled tracks and
assignments are cached in `data/interim/i24/`. The assignment cache is
redone when the network, the ramp areas or the `ramps` settings change;
**delete the folder after changing any `sampling` parameter**. `verify` should end with
`outputs match the reference exactly`.

## 4. Outputs (`data/processed/i24/`)

| File | Contents |
|---|---|
| `traffic.npz` | `traffic` float32 (T, N, 3) = [count, flow, speed]; `observed_mask` bool (T, N), True when a vehicle is on the observed part; `observed_length_m` float32 (10, N): observed length of every segment on every day (recordings in `metadata.json` order) |
| `nodes.csv` | one row per segment, row = node id: `edge_id`, `name` (`WB 01`…, `EB 01`…, ramps), `highway`, `direction`, network nodes `u`/`v`, mile markers `from_mi`/`to_mi` (direction of travel), `length_m`, `observed_length_min_m`/`observed_length_mean_m` over the days, reference `free_flow_kmh` (**not applied**) |
| `adjacency.csv` | directed links `from`, `to`, `distance` (m between segment midpoints, including any dropped segment between them) |
| `metadata.json` | pieces, per-day date and clock time of t = 0, time trimming, assignment statistics (per ramp: fragments counted, lane fragments stitched to through vehicles), the ramp areas, the full config |

There are no geographic coordinates: I-24 MOTION publishes road coordinates
only (see [`network/README.md`](network/README.md)).

**Never build a training window across a piece boundary**
(`metadata.json["recording_boundaries"]`, as in pNEUMA). Pieces split days
and the camera outages within a day.

## 5. What the pipeline does

| Stage | What happens | Key settings (`config.yaml`) |
|---|---|---|
| 1. check | every raw file exists and matches its SHA-256 | `raw_checksums.sha256` |
| 2. downsample | 25 Hz trajectories → 1 Hz and 5 Hz; road coordinates mapped to a local plane | `sampling` |
| 3. assignment | every 5 Hz sample to a segment in road coordinates (`assign.py`). Direction = the side of the road the fragment drives on (1% of fragments carry a contradicting direction label). Mainline: the direction's segment at the sample's milepost. Ramp: only inside the ramp's designated area, beyond the through lanes (> 18 m from the median): always on the ramp itself; in its acceleration / deceleration lane only for fragments that pass the ramp itself or first appear (on-ramp) / are last seen (off-ramp) in the lane, unless stitching shows the fragment continues a through vehicle across a fragment break. Everything else beyond the through lanes (e.g. the weaving lane between Hickory Hollow on and Bell Rd off, westbound) is mainline. | `ramps` |
| 4. camera gaps | trajectories are fragments (median 209 m, 10 s; ~30 per vehicle), and vehicles are lost where one camera hands over to the next. Per day, a 10 m cell of a mainline segment is left out when the flow across the road (mainline plus acceleration / deceleration-lane traffic) is below 85% of the median of its section between ramp junctions. Ramps, and the mainline alongside a ramp area, where the flow changes by design, count as observed. The gaps sit in the same places on most days, but the camera setup changed between days (e.g. from 30 Nov), so they are found day by day. | `camera_gaps` |
| 5. aggregation | Edie time spent / distance travelled per (5 s bin, segment) over the observed cells only; count is scaled to the full segment length so it is comparable across days | `sampling.bin_seconds` |
| 5. time trimming | a bin is kept when every normally active quarter-mile zone of each direction has a vehicle within ±30 s (camera outages, start and end of a day) | `coverage` |
| 6. selection | segments with traffic on every day and ≥ 20 m observed on every day | `camera_gaps.min_observed_m` |

## 6. Road network and ramp areas

The network in [`network/`](network/README.md) has ~200 m mainline segments
per direction (extent and lateral position from the trajectories), cut at
the ramp junctions. The ramps come from the map:

- the I-24 MOTION `ramp_and_landmark_layer` gives each ramp's start and end
  milepost (its acceleration or deceleration lane) and the interchanges'
  cross streets;
- a frozen OpenStreetMap extract (`network/osm_motorway_links.geojson`), put
  into road coordinates with the I-24 MOTION `mile_marker_layer`, gives the
  ramp itself: the part of the OSM ramp 18–38 m from the median, where the
  cameras see it. Where the vehicles stay in view further than the OSM line
  (WB Old Hickory off), the ramp itself is extended towards the cross street
  through cells with clearly more traffic than next to ramp-free mainline;
- designated area = landmarks + ramp itself; junction = where the ramp
  itself meets the lane / mainline.

A ramp is in the network when its junction lies inside camera coverage: 11
of the 13 ramps. `python -m preprocessing.i24.build_network` rebuilds
`network/ramp_areas.csv` and `network/edges.geojson` from the raw auxiliary
layers (sha256 in `build_network.py`), the OSM extract and the cached tracks
(byte-identical).

## 7. Known limitations

- Trajectories are fragments, and some vehicles are lost or tracked twice
  where one camera hands over to the next. Lost stretches below 85% of the
  section's flow are left out; smaller losses and the double-tracked spots
  remain (the spots add ~0.6–0.9% vehicle-km). For example EB 07 reads ~8%
  below its neighbours.
- `EB 12` (mile 60.84–60.96) is not in the dataset: from 30 Nov to 2 Dec the
  cameras lose its vehicles along all of it. `EB 11` links straight to
  `EB 13`.
- 11 of the 13 ramps are in the dataset. EB Bell Rd off lies before the
  eastbound cameras start (59.40); EB Old Hickory on merges at 62.91, after
  they end (62.79). Their vehicles count on the mainline.
- Ramp counts in an acceleration / deceleration lane depend on fragments:
  a through vehicle whose fragment breaks inside the lane looks like a ramp
  vehicle. Stitching removes the breaks it finds; the remainder, estimated
  with the stitcher's recall on outer-lane breaks (40%), is about 4% of all
  ramp time and about 8% for the two long Old Hickory lanes (WB on 1.3 km,
  EB off 0.6 km). Ramps counted on the ramp itself alone have no such error.
- A ramp's count covers its whole designated area, so long areas (WB Old
  Hickory on, 1.55 km) hold more vehicles at a time than short ones.
- No geographic coordinates (road coordinates only).
- Thanksgiving (24 Nov, ~45% of the usual morning flow, no congestion) and
  the whole of Black Friday (06:00–17:00) are included as recorded.
  Westbound carries the morning congestion; eastbound flows freely almost
  all the time.
- Timestamps run on two 25 Hz grids 20 ms apart (about half the trajectories
  each), so counting vehicles at one exact timestamp finds only about half of
  them. Count and flow here integrate time and distance per trajectory and
  are not affected.
