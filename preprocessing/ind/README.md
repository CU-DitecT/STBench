# inD location 2 → per-segment traffic dataset

This pipeline turns the raw [inD](https://levelxdata.com/ind-dataset/) drone
trajectories of location 2 (Aachen: the junction of Bismarckstraße,
Schlossstraße and Rehmannstraße) into a road-segment traffic dataset for
spatio-temporal forecasting. Each approach segment gets three features in 1 s bins:

| Feature | Definition (Edie, per segment and bin) | Unit |
|---|---|---|
| average vehicle count | total time vehicles spent on the segment ÷ 1 s | vehicles |
| flow | total distance travelled along it ÷ (observed length × 1 s) | veh/h |
| speed | total distance ÷ total time; **NaN when no vehicle is on the segment** | km/h |

At 1 s the count is close to "how many vehicles are on the segment right now":
the observed stretches are 23–45 m, so most non-empty bins hold a whole number.
The mean of five 1 s values equals the 5 s value exactly.

Running it reproduces the reference dataset **exactly**. `verify.py` checks
that byte for byte.

| | |
|---|---|
| Tensor | `traffic` **(14547, 8, 3)**: time × segment × [count, flow, speed], 4.0 h |
| Recordings | all 12 of location 2 (18–29), one continuous piece each; Tuesday and Wednesday, 16:00–19:00 |
| Segments | 8 directed approach segments, inbound and outbound for each of the 4 arms |
| Graph | 12 directed links: every inbound segment → the outbound segments of the other three arms (no U-turns) |
| Vehicles | cars and trucks/buses (pedestrians and bicycles excluded) |

The matching, aggregation and quality stages are those of the
[pNEUMA pipeline](../pneuma/README.md), imported from `preprocessing/pneuma`.

---

## 1. Setup

Same environment as pNEUMA: Python 3.10 with the pinned versions in
[`../requirements.txt`](../requirements.txt).

```bash
conda create -n stbench python=3.10
conda activate stbench
pip install -r preprocessing/requirements.txt
```

Run every command below **from the repository root**.

## 2. Raw data: where to put it

Request the inD dataset at <https://levelxdata.com/ind-dataset/> (free for
non-commercial research). From its `data/` folder, copy the files of
recordings **18 to 29**, unmodified, to `data/raw/ind/` (36 files, 1.2 GB; the
`NN_background.png` images are not needed):

```text
<repository root>/
├── data/
│   ├── raw/ind/                    ← you place the 36 CSVs here
│   │   ├── 18_recordingMeta.csv
│   │   ├── 18_tracks.csv
│   │   ├── 18_tracksMeta.csv
│   │   ├── ...
│   │   └── 29_tracksMeta.csv
│   ├── interim/ind/                ← created: caches (~20 MB)
│   └── processed/ind/              ← created: the dataset
└── preprocessing/ind/              ← this folder
```

Copying the whole `data/` folder there works too; only the 36 files listed in
`raw_checksums.sha256` are read. The pipeline refuses to run if one of them is
missing or differs from the reference. To check by hand:

```bash
(cd data/raw/ind && sha256sum -c ../../../preprocessing/ind/raw_checksums.sha256)
```

`data/` is in `.gitignore`. Raw data, caches and outputs are never committed.

## 3. Run

```bash
python -m preprocessing.ind.preprocess        # full pipeline
python -m preprocessing.ind.verify            # compare with the reference digests
python -m preprocessing.ind.visualize         # optional: count chart and video
```

A clean run takes about 5 seconds. Downsampled tracks and matching results
are cached in `data/interim/ind/`. **Delete that folder after changing any
`sampling` or `matching` parameter** in `config.yaml`; the caches don't track
parameters. `verify` should end with `outputs match the reference exactly`.

## 4. Outputs (`data/processed/ind/`)

Same files and formats as pNEUMA (see its README for details):

| File | Contents |
|---|---|
| `traffic.npz` | `traffic` float32 (T, N, 3) = [count, flow, speed]; `observed_mask` bool (T, N), True when at least one vehicle is on the segment. Speed is NaN exactly where the mask is False. |
| `nodes.csv` | one row per segment, row = node id: `edge_id`, `osm_edge_id`, `osm_u`/`osm_v`, `name` (arm and direction), `highway`, `length_m`, observed stretch `observed_from_m`/`observed_to_m`/`observed_length_m`, `clipped`, reference `free_flow_kmh` (**not applied**), `lat`/`lon` of the observed stretch's midpoint |
| `adjacency.csv` | directed links `from`, `to`, `distance` (m between segment midpoints along the network) |
| `segments.geojson` | observed stretch of every segment |
| `metadata.json` | recording boundaries, **`recordings`** (weekday, start hour, duration of each recording), drift-check table, and the full config used |

**Never build a training window across a recording boundary**: the 12
recordings are concatenated, and `metadata.json["recording_boundaries"]` gives
the rows of each (`start`/`end`, end exclusive). inD publishes only the weekday
and the start hour of a recording, not the date.

## 5. What the pipeline does

| Stage | What happens | Key settings (`config.yaml`) |
|---|---|---|
| 1. check | every raw file exists and matches its SHA-256; every recording is at location 2 | `raw_checksums.sha256` |
| 2. downsample | 25 Hz tracks (local frame + UTM origin) → lon/lat, 1 Hz (drift check) and 5 Hz (matching), keeping each track's last sample | `sampling.matching_hz` |
| 3. quality | drift check as in pNEUMA; no recording is flagged | `drift_check` |
| 4. vehicles | cars and trucks/buses. Bicycles are excluded: they move differently from cars on the same road (+4.7 km/h in queues, −10.9 km/h above 30 km/h). Tracks that never move >10 m are dropped as parked (236 of 2436). | `sampling` |
| 4. matching | pNEUMA's 5 Hz direction-checked matching, smoothing and segment visits | `matching` |
| 5. clipping | the camera sees only the junction, so every segment is clipped to its observed stretch: the 1st–99th percentile of moving positions along it, with **all recordings pooled** (one fixed camera; intersecting per recording would cut the quiet side streets to whatever the emptiest recording showed). Inbound stretches end at the junction, outbound ones start there. | `clipping` |
| 6. aggregation | Edie time spent / distance travelled per (1 s bin, segment) inside the observed stretch. No coverage trimming: one camera, whole recordings kept. | `sampling.bin_seconds` |
| 7. selection | segments with traffic in every recording and ≥ 20 m observed: all 8 | `clipping.min_observed_m` |
| 7. graph | a link i → j only when i is observed up to the junction and j from it | |

## 6. Road network

The trajectories are matched to a frozen network in [`network/`](network/README.md):
8 approach segments derived from an OpenStreetMap snapshot, where OSM's
two-node junction is merged into one node.
`python -m preprocessing.ind.build_network` rebuilds `edges.geojson` from the
committed snapshot.

## 7. Known limitations

- Light traffic: about 2 moving vehicles are in view on average, and 76% of
  (bin, segment) cells are empty, so speed is NaN there. Fill or mask it in the model.
- Observed stretches are short (23–45 m): the camera covers the junction and
  little of each arm.
- Rehmannstraße is nearly empty (9–13 veh/h). About half of its outbound
  vehicle time is one car that turns in and parks for the last 9 minutes of
  recording 24: it moved more than 10 m, so the parked-vehicle rule keeps it.
- 1 s bins, unlike pNEUMA's 5 s; average five consecutive bins to compare.
