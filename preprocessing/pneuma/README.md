# pNEUMA → per-segment traffic dataset

This pipeline turns the raw [pNEUMA](https://open-traffic.epfl.ch/) drone
trajectories (Athens, October 2018) into a road-segment traffic dataset for
spatio-temporal forecasting. Each road segment gets three features in 5 s bins:

| Feature | Definition (Edie, per segment and bin) | Unit |
|---|---|---|
| average vehicle count | total time vehicles spent on the segment ÷ 5 s | vehicles |
| flow | total distance travelled along it ÷ (observed length × 5 s) | veh/h |
| speed | total distance ÷ total time; **NaN when no vehicle is on the segment** | km/h |

Running it reproduces the reference dataset **exactly**. `verify.py` checks
that byte for byte.

| | |
|---|---|
| Tensor | `traffic` **(2644, 263, 3)**: time × segment × [count, flow, speed] |
| Recordings | 18 of 20 kept, split into 19 continuous pieces (5 s bins) |
| Segments | 263 directed road segments carrying 93% of all vehicle time; 39 clipped to the drones' view |
| Graph | 403 directed links (segment i → j when at least 5 vehicles drive from i to j, directly or across a short connector; no U-turns), one connected network |
| Vehicles | cars, taxis, buses, medium and heavy vehicles (motorcycles, bicycles, pedestrians excluded) |

---

## 1. Setup

Python 3.10 with the pinned versions in [`../requirements.txt`](../requirements.txt) (other versions
will very likely give the same numbers, but `verify.py` only promises exact
equality with these):

```bash
conda create -n pneuma python=3.10
conda activate pneuma
pip install -r preprocessing/requirements.txt
```

Run every command below **from the repository root**.

## 2. Raw data: where to put it

Download the pNEUMA recordings from <https://open-traffic.epfl.ch/> (free
registration). For each of the 20 sessions, take the **all-drones file (`dX`)**.
Keep the original file names and put all 20 CSVs, unmodified, in
`data/raw/pneuma/`:

```text
<repository root>/
├── data/
│   ├── raw/pneuma/                 ← you place the 20 CSVs here (37 GB)
│   │   ├── 20181024_dX_0830_0900.csv
│   │   ├── 20181024_dX_0900_0930.csv
│   │   ├── ...
│   │   └── 20181101_dX_1000_1030.csv
│   ├── interim/pneuma/             ← created: caches (~2 GB)
│   └── processed/pneuma/           ← created: the dataset
└── preprocessing/pneuma/           ← this folder
```

| Day | Sessions (start of each 30 min slot) |
|---|---|
| 2018-10-24 | 08:30, 09:00, 09:30, 10:00, 10:30 |
| 2018-10-29 | 08:00, 08:30, 09:00, 09:30, 10:00 |
| 2018-10-30 | 08:00, 08:30, 09:00, 09:30, 10:00 |
| 2018-11-01 | 08:00, 08:30, 09:00, 09:30, 10:00 |

All 20 are required, including the two excluded ones, because the drift check
compares every recording with all the others. `raw_checksums.sha256` lists the
expected SHA-256 of every file, and the pipeline refuses to run if a file is
missing or different. To check by hand:

```bash
(cd data/raw/pneuma && sha256sum -c ../../../preprocessing/pneuma/raw_checksums.sha256)
```

`data/` is in `.gitignore`. Raw data, caches and outputs are never committed.

## 3. Run

```bash
python -m preprocessing.pneuma.preprocess        # full pipeline
python -m preprocessing.pneuma.verify            # compare with the reference digests
python -m preprocessing.pneuma.visualize         # optional figures and GIFs
```

The first run takes about 5 minutes on a 32-core machine. It runs `workers`
(default 5) processes in parallel, each using up to ~6 GB of RAM; lower
`workers` in `config.yaml` on smaller machines. Hashing the raw files takes about 2
minutes; `--skip-checksums` only checks that they exist. Downsampled tracks
and matching results are cached in `data/interim/pneuma/`, so later runs only
redo the fast aggregation stages. **Delete that folder after changing any
`sampling` or `matching` parameter** in `config.yaml`; the caches don't track
parameters.

`verify` should end with `outputs match the reference exactly`.

## 4. Outputs (`data/processed/pneuma/`)

| File | Contents |
|---|---|
| `traffic.npz` | `traffic` float32 (T, N, 3) = [count, flow, speed]; `observed_mask` bool (T, N), True when at least one vehicle is on the segment. Speed is NaN exactly where the mask is False; count and flow never are NaN. |
| `nodes.csv` | one row per segment, row = node id: `edge_id` (in the network snapshot), OSM `osm_u`/`osm_v`/`osm_key`, `name`, `highway`, `length_m`, observed stretch `observed_from_m`/`observed_to_m`/`observed_length_m`, `clipped`, reference `free_flow_kmh` (85th percentile speed, **not applied** anywhere), `lat`/`lon` of the observed stretch's midpoint |
| `adjacency.csv` | directed links `from`, `to`, `distance` (m between segment midpoints along the network); no self-loops |
| `segments.geojson` | observed stretch of every segment as a line with its `node_id`; GitHub and QGIS render it as a map |
| `metadata.json` | recording pieces, trimming per recording, exclusions with reasons, drift-check table, and the full config used |

**Time axis: never build a training window across a piece boundary.**
`metadata.json["recording_boundaries"]` lists one entry per continuous piece:

```json
{"recording": "20181029_dX_0930_1000", "piece": 1, "start": 1053, "end": 1149,
 "t_start_s": 385.0, "t_end_s": 865.0}
```

`start`/`end` are row indices into `traffic` (end exclusive), and
`t_start_s`/`t_end_s` are seconds into the recording. Consecutive pieces are
different recordings, or gaps inside one recording where drones were not
recording.

```python
import json
import numpy as np

root = "data/processed/pneuma"
data = np.load(f"{root}/traffic.npz")
traffic, observed = data["traffic"], data["observed_mask"]
meta = json.load(open(f"{root}/metadata.json"))
for piece in meta["recording_boundaries"]:
    x = traffic[piece["start"]:piece["end"]]   # continuous 5 s bins
    # ... cut forecasting windows inside x only
```

## 5. What the pipeline does

| Stage | What happens | Key settings (`config.yaml`) |
|---|---|---|
| 1. check | every raw file exists and matches its SHA-256 | `raw_checksums.sha256` |
| 2. downsample | 25 Hz tracks → 1 Hz (checks, plots) and 5 Hz (matching), keeping each track's last sample | `sampling.matching_hz` |
| 3. quality | **extent:** all points lie in the bbox. **drift:** moving traffic in 3 m cells that no other recording drives through ("orphans"); a recording is drifted when >1% of its moving points are orphans and <50% of those are within 8 m of a road | `drift_check` |
| 3. exclusions | 2018-10-24 08:30: drone misalignment, tracks shifted ~30 m onto rooftops (5.7% orphans). 2018-10-30 09:30: the drone over Syntagma / Panepistimiou–Stadiou is missing for the whole recording, which would remove ~22 arterials from every day. | `recordings.exclude` |
| 4. vehicles | motorcycles excluded (they move ~3× faster than cars in congestion), also bicycles and pedestrians; tracks that never move >10 m are dropped as parked | `sampling` |
| 4. matching | each 5 Hz sample → nearest edge within 20 m whose direction at that point is within ±45° of the vehicle heading (±1 s centred difference, carried through stops) | `matching` |
| 4. smoothing | 3 s glitch window: an A→x→A bounce is folded back into A; an A→x→B gap is split by distance. Intersection fix: unconnected neighbours that leave or reach the same node (matched straight ahead, then turned) are relabelled, up to 9 s. Unmatched runs at a trip's start or end (parking) are dropped. | `matching` |
| 4. visits | each trip becomes edge visits with entry/exit times interpolated by distance; skipped short edges are bridged by shortest path (≤ 2 × gap + 20 m). Within 0.04 s (p90) of a 25 Hz reference. | `matching.bridge_*` |
| 5. clipping | an edge's observed stretch is the 1st–99th percentile of moving positions along it, snapped to an end within max(10 m, 10% of length), intersected over all kept recordings. Partly visible side streets only count the visible part. | `clipping` |
| 6. aggregation | Edie time spent / distance travelled per (5 s bin, edge), counting only movement inside the observed stretch | `sampling.bin_seconds` |
| 6. coverage trim | coverage of a bin = share of the recording's normally active 40 m cells containing any tracked object (all types, parked included). Bins below 0.9 × the recording's median are dropped, with 1 extra bin at each edge of a gap; pieces under 2 min are dropped. Removes drones starting late, stopping early or dropping out (13% of bins). | `coverage` |
| 7. selection | segments with traffic in every kept recording and ≥ 20 m observed; links from the vehicle movements between them; then only the largest connected network (1 detached segment dropped) | `clipping.min_observed_m`, `links` |

## 6. Road network

The trajectories are matched to a frozen OpenStreetMap snapshot in
[`network/`](network/README.md): 923 directed edges and 516 intersections from
the January 2026 drive network of the study bbox. It's committed so results
don't depend on live OSM data. `fetch_network.py` can download a fresh copy for
comparison, but a fresh copy changes edge ids and therefore the outputs.

## 7. Reproducibility notes

- `expected_outputs.json` holds SHA-256 digests of the tensor, mask,
  `nodes.csv`, `adjacency.csv` and the piece boundaries. After an *intended*
  change, run `verify --write` to record the new reference.
- Measured on the reference machine (32 cores, 60 GB RAM): a clean run from the
  raw CSVs takes 5 min (including hashing), with at most 5.7 GB per process.
  A rerun with warm caches takes about 1 min.
- `visualize.py` writes `recordings_overview.png`,
  `segments_<recording>.gif` and `vehicles_<recording>.gif` (plus MP4s when
  ffmpeg is installed) to `data/processed/pneuma/visuals/`. The satellite
  background is downloaded from Esri World Imagery (`--no-satellite` to skip).

## 8. Known limitations

- Speed is undefined (NaN) in 24% of bins, where no vehicle is on the segment.
  Fill or mask it in the model.
- Motorcycles (26% of observations) are excluded, so counts describe 4-wheel
  traffic only.
- Counts include vehicles queueing or stopped on the road. Vehicles that are
  parked for the whole recording are excluded.
- Six busy edges at the edge of the drones' view (around Syntagma) are not in
  the segment set: they are either unobserved in some recording or have less
  than 20 m observed.
- Links come from the trajectories, not from the map: i → j when at least 5
  matched vehicles leave i and next reach j. Many intersections are made of
  connectors shorter than 20 m that fail the selection; vehicles crossing them
  still link the segments on both sides. Turns that (almost) no vehicle makes
  are not linked, and U-turns never are.
- Vasileos Georgiou A' (Syntagma, 1% of the vehicle time) passes the selection
  but no vehicle drives between it and another selected segment, so it is
  dropped.
