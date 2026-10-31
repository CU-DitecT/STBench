# NGSIM US-101 → per-segment traffic dataset

This pipeline turns the [NGSIM](https://data.transportation.gov/d/8ect-6jqj)
US-101 vehicle trajectories (Hollywood Freeway, Los Angeles, southbound,
15 June 2005, 07:50–08:35) into a road-segment traffic dataset for
spatio-temporal forecasting. Each segment gets three features in 1.5 s bins:

| Feature | Definition (Edie, per segment and bin) | Unit |
|---|---|---|
| average vehicle count | total time vehicles spent on the segment ÷ 1.5 s | vehicles |
| flow | total distance travelled along it ÷ (observed length × 1.5 s) | veh/h |
| speed | total distance ÷ total time; **NaN when no vehicle is on the segment** | km/h |

Running it reproduces the reference dataset **exactly**. `verify.py` checks
that byte for byte.

| | |
|---|---|
| Tensor | `traffic` **(1770, 23, 3)**: time × segment × [count, flow, speed], one continuous piece of 44.25 min |
| Segments | 21 mainline segments of 29–31 m (all lanes together) + the on-ramp and the off-ramp |
| Graph | 22 directed links: the mainline chain, on-ramp → mainline 07 (at the merge), mainline 13 → off-ramp (at the diverge) |
| Vehicles | autos and trucks (45 motorcycles excluded) |

Bin size and sampling are chosen per dataset; they differ from pNEUMA (5 s)
and inD (1 s). The matching and aggregation stages are those of the
[pNEUMA pipeline](../pneuma/README.md), with matching restricted by NGSIM's lane ids.

---

## 1. Setup

Same environment as pNEUMA: Python 3.10 with the pinned versions in
[`../requirements.txt`](../requirements.txt). Run every command
**from the repository root**.

## 2. Raw data: where to put it

Download the table *Next Generation Simulation (NGSIM) Vehicle Trajectories
and Supporting Data* from data.transportation.gov
(<https://data.transportation.gov/d/8ect-6jqj>, Export → CSV), either the whole
table (all four locations) or only the rows with `Location` = `us-101`
(4,802,933 rows, 0.6 GB). Save it as:

```text
<repository root>/
├── data/
│   ├── raw/ngsim/ngsim.csv         ← you place the CSV here
│   ├── interim/ngsim/              ← created: caches (~70 MB)
│   └── processed/ngsim/            ← created: the dataset
└── preprocessing/ngsim/            ← this folder
```

Exports of the same data can differ byte for byte (row order, other
locations), so instead of a file checksum the pipeline checks a digest of the
US-101 trajectory content after loading (`raw_content.json`) and refuses to
run if it differs. The reference file was a `us-101`-only export with SHA-256
`cbf0f21464592d696e30850c8d3ff0c40451eb526215b0f97efc28bbb2b5ecc4`.

`data/` is in `.gitignore`. Raw data, caches and outputs are never committed.

## 3. Run

```bash
python -m preprocessing.ngsim.preprocess      # full pipeline
python -m preprocessing.ngsim.verify          # compare with the reference digests
python -m preprocessing.ngsim.visualize       # optional: overview figure
```

A clean run takes about 25 s, most of it reading the CSV. Downsampled tracks
and matching results are cached in `data/interim/ngsim/`; `--skip-checksums`
skips reading the CSV when the cache exists. **Delete that folder after
changing any `sampling`, `lane_groups` or `matching` parameter** in
`config.yaml`; the caches don't track parameters. `verify` should end with
`outputs match the reference exactly`.

## 4. Outputs (`data/processed/ngsim/`)

Same files and formats as pNEUMA (see its README for details):

| File | Contents |
|---|---|
| `traffic.npz` | `traffic` float32 (T, N, 3) = [count, flow, speed]; `observed_mask` bool (T, N), True when at least one vehicle is on the segment. Speed is NaN exactly where the mask is False. |
| `nodes.csv` | one row per segment, row = node id: `edge_id`, `name` (`mainline 01`…`21`, `on-ramp (Ventura Blvd)`, `off-ramp (Cahuenga Blvd)`), `highway`, network nodes `u`/`v`, position along the centreline `from_m`/`to_m`, `length_m`, observed stretch `observed_from_m`/`observed_to_m`/`observed_length_m`, `clipped`, reference `free_flow_kmh` (**not applied**), `lat`/`lon` |
| `adjacency.csv` | directed links `from`, `to`, `distance` (m between segment midpoints) |
| `segments.geojson` | observed stretch of every segment |
| `metadata.json` | the piece boundary, **`recordings`** (clock time of t = 0: 2005-06-15 07:49:39.7 PDT), coverage trimming, matching statistics, and the full config used |

The dataset is one piece: rows 0–1769 cover t = 45–2700 s after the first
frame, i.e. 07:50:24.7–08:34:39.7.

## 5. What the pipeline does

| Stage | What happens | Key settings (`config.yaml`) |
|---|---|---|
| 1. load | US-101 rows; 704,000 rows repeated exactly in the published table are dropped; content digest checked | `raw_content.json` |
| 2. downsample | 10 Hz → 1 Hz (coverage check, plots) and 5 Hz (matching). Vehicle ids restart in each 15-minute file, so a new track starts at an id change or a gap > 1 s. | `sampling.matching_hz` |
| 3. vehicles | autos and trucks; motorcycles are excluded (45 tracks): in congestion they move 7.7 km/h faster than cars in the same lane, the same rule as in pNEUMA. Trucks move like cars (−0.4 km/h). | `sampling.exclude_types` |
| 3. matching | pNEUMA's 5 Hz direction-checked matching, restricted by lane id: lanes 1–6 (incl. the auxiliary lane) match only mainline segments, lanes 7–8 only the ramps. Result: 117,482 direct transitions, none bridged, 52 jumps. | `lane_groups`, `matching` |
| 4. clipping | observed stretch as in pNEUMA. Where the camera picks up or loses most vehicles (the ramps and the two end segments), the stretch starts where 95% of tracks have appeared and ends before 5% disappear, so almost every vehicle crosses all of it. Without this, ramp flow read ~27% low. | `clipping` |
| 5. aggregation | Edie time spent / distance travelled per (1.5 s bin, segment) | `sampling.bin_seconds` |
| 5. coverage trim | NGSIM tracks a vehicle only once it enters after the camera starts, so the section fills over the first ~45 s and empties at the end. Coverage (share of normally active 40 m cells holding a vehicle) is judged in 5 s windows, independent of the bin size; windows below 0.9 × median are dropped. Removes 45 s at the start and 72 s at the end. | `coverage` |

Checks on the result: no vehicle skips a segment (at 5 Hz every mainline
crossing has ≥ 4 samples); 0.6% of crossings take less than one 1.5 s bin,
which loses nothing because count and flow integrate time and distance. Flow
is conserved along the mainline and through both ramps (7,477 + 576 =
8,054 veh/h at the merge; 8,043 vs 7,730 + 310 at the diverge).

## 6. Road network

The network in [`network/`](network/README.md) is derived from the
trajectories, not from OpenStreetMap (whose ramp junctions are 80–100 m off
the real merge and diverge here): a lane-centre mainline cut into 21 nearly equal pieces, with
the merge and diverge exactly at segment breaks.
`python -m preprocessing.ngsim.build_network` rebuilds it from the raw data
(byte-identical).

## 7. Known limitations

- One 44-minute recording: training, validation and test splits have to be
  cut in time from the same morning.
- The ramps are short in view (33 m and 32 m observed) and empty in ~63% of
  bins, so their speed is mostly NaN. The mainline is almost never empty
  (0.005% of bins).
- 40 vehicles (0.7%) move from the rightmost lane into the on-ramp lane
  before the merge to take the off-ramp. For that stretch they count on the
  on-ramp segment; these are most of the 52 matching "jumps".
- `Local_Y` in the raw data is shifted by up to 12 m between the three
  15-minute files; the pipeline uses the Global coordinates, which agree.
