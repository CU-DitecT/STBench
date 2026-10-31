"""Stage 3 of the I-24 pipeline: every 5 Hz sample to a network segment, in
road coordinates (milepost = x_ft / 5280, lateral = y_ft).

- Direction: the side of the road a fragment drives on (y > 0 westbound),
  which some fragments' direction labels contradict.
- Mainline: the direction's segment covering the sample's milepost.
- Ramps: only inside the ramp's designated area (network/ramp_areas.csv),
  beyond the through lanes, on the ramp's side:
    * on the ramp itself: always;
    * in its acceleration / deceleration lane: only for fragments that pass
      the ramp itself, or that first appear in the lane (on-ramp) or are last
      seen there (off-ramp) - unless the fragment continues a through vehicle
      across a fragment break, found by stitching: the neighbouring fragment
      ends just before (on-ramp) / starts just after (off-ramp), where its
      speed puts it, in the same lateral position, and is not ramp traffic.
  Everything else beyond the through lanes is mainline.
- Output: movement pieces (edge, t0, t1, dist, a0, a1) between consecutive
  samples, in the pNEUMA matcher's format, so the shared aggregation applies.
"""
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from .prepare import FT, interim_files

MI = 1609.344


def _fragments(track):
    first = np.r_[0, np.flatnonzero(np.diff(track)) + 1]
    last = np.r_[first[1:] - 1, len(track) - 1]
    return first, last, np.repeat(np.arange(len(first)), last - first + 1)


def assign_recording(name, config):
    """Movement pieces and assignment statistics for one day (cached)."""
    paths, sampling, rule = config["paths"], config["sampling"], config["ramps"]
    interim = Path(paths["interim_dir"])
    out, stats_path = interim / f"assigned_{name}.npz", interim / f"assigned_stats_{name}.json"
    key = hashlib.sha256(b"".join(Path(p).read_bytes() for p in (paths["network"], paths["ramp_areas"]))
                         + json.dumps([rule, sampling["parked_max_displacement_m"]], sort_keys=True).encode()
                         ).hexdigest()
    if out.exists() and stats_path.exists() and json.loads(stats_path.read_text()).get("key") == key:
        return name, json.loads(stats_path.read_text())

    edges = gpd.read_file(paths["network"])
    areas = pd.read_csv(paths["ramp_areas"])
    d = np.load(interim_files(interim, name)[1])                 # 5 Hz
    order = np.lexsort((d["time"], d["track"]))
    track, t = d["track"][order], d["time"][order]
    mm, y = d["x_ft"][order] / 5280.0, d["y_ft"][order] * FT
    label = np.sign(d["lane"][order]).astype(int)
    first, last, frag = _fragments(track)
    n = len(first)

    # direction from the side of the road; parked fragments dropped
    fdir = np.where(np.bincount(frag, weights=np.sign(y), minlength=n) > 0, -1, 1)
    start_x, start_y = mm[first][frag] * MI, y[first][frag]
    moving = np.maximum.reduceat(np.hypot(mm * MI - start_x, y - start_y), first) \
        >= sampling["parked_max_displacement_m"]
    pdir = fdir[frag]
    ok = moving[frag] & (np.sign(y) == -pdir)                    # on its own side of the road
    wide = ok & (np.abs(y) > rule["through_lanes_m"])
    edge = np.full(len(t), -1, dtype=np.int64)

    for dname, sgn in (("WB", -1), ("EB", 1)):                   # mainline by milepost
        main = edges[edges.highway == f"{dname}_main"]
        lo, hi = np.minimum(main.from_mi, main.to_mi).values, np.maximum(main.from_mi, main.to_mi).values
        s = np.argsort(lo)
        k = np.searchsorted(lo[s], mm, side="right") - 1
        hit = moving[frag] & (pdir == sgn) & (k >= 0) & (mm <= hi[s][np.clip(k, 0, None)])
        edge[hit] = main.edge_id.values[s][k[hit]]

    # fragment-break stitching: neighbouring fragments of the same direction
    v_end = np.where(t[last] > t[np.maximum(last - 1, first)],
                     (mm[last] - mm[np.maximum(last - 1, first)]) / np.maximum(t[last] - t[np.maximum(last - 1, first)], 1e-9), 0.0)
    end_order, start_order = np.argsort(t[last]), np.argsort(t[first])
    end_t, start_t = t[last][end_order], t[first][start_order]
    gap_lo, gap_hi = rule["stitch_gap_s"]

    def partner(k, before):
        if before:     # fragment that ended just before k started
            t0, m0, y0 = t[first[k]], mm[first[k]], y[first[k]]
            a, b = np.searchsorted(end_t, [t0 - gap_hi, t0 - gap_lo])
            cand = end_order[a:b]
            cand = cand[(cand != k) & (fdir[cand] == fdir[k])]
            pred = mm[last[cand]] + v_end[cand] * (t0 - t[last[cand]])
            yy = y[last[cand]]
        else:          # fragment that started just after k ended
            t0, m0, y0 = t[last[k]], mm[last[k]], y[last[k]]
            a, b = np.searchsorted(start_t, [t0 + gap_lo, t0 + gap_hi])
            cand = start_order[a:b]
            cand = cand[(cand != k) & (fdir[cand] == fdir[k])]
            pred, m0 = m0 + v_end[k] * (t[first[cand]] - t0), mm[first[cand]]
            yy = y[first[cand]]
        hit = cand[(np.abs(pred - m0) * MI < rule["stitch_along_m"]) & (np.abs(yy - y0) < rule["stitch_lateral_m"])]
        return int(hit[0]) if len(hit) else -1

    ramp_stats = {}
    for _, r in areas[areas.kept].iterrows():
        sgn = -1 if r.direction == "WB" else 1
        ramp_edge = int(edges.edge_id[edges.ramp == r.ramp].iloc[0])
        in_area = wide & (pdir == sgn) & (mm >= r.area_from) & (mm <= r.area_to)
        itself = in_area & (mm >= r.ramp_from) & (mm <= r.ramp_to)
        lane = in_area & ~itself
        via = np.zeros(n, bool)
        via[frag[itself]] = True
        by_end = (lane[first] if r.kind == "on" else lane[last]) & ~via
        ramp_frag = via | by_end
        through = [k for k in np.flatnonzero(by_end)
                   if (p := partner(k, before=r.kind == "on")) >= 0 and not ramp_frag[p]]
        final = ramp_frag.copy()
        final[through] = False
        points = in_area & final[frag]
        edge[points] = ramp_edge
        ramp_stats[r.ramp] = {"fragments_via_ramp_itself": int(via.sum()), "fragments_by_start_or_end": int(by_end.sum()),
                              "excluded_through_breaks": len(through), "points": int(points.sum())}

    # movement pieces between consecutive samples, on the earlier sample's segment
    length = np.abs(edges.to_mi.values - edges.from_mi.values) * MI
    start_mi = edges.from_mi.values
    i = np.flatnonzero((frag[:-1] == frag[1:]) & (edge[:-1] >= 0)
                       & (np.diff(t) > 0) & (np.diff(t) <= rule["max_step_s"]))
    e = edge[i]
    a0 = np.clip(np.abs(mm[i] - start_mi[e]) * MI, 0, length[e])
    a1 = np.clip(np.abs(mm[i + 1] - start_mi[e]) * MI, 0, length[e])
    np.savez_compressed(out, edge=e.astype(np.int32), t0=t[i], t1=t[i + 1],
                        dist=(np.abs(mm[i + 1] - mm[i]) * MI).astype(np.float32),
                        a0=a0.astype(np.float32), a1=a1.astype(np.float32))
    on_ramp = np.isin(edge, edges.edge_id[edges.highway.str.endswith("_ramp")])
    stats = {"key": key, "fragments": int(n), "parked_fragments": int((~moving).sum()),
             "direction_label_differs": int((label[first] != fdir).sum()),
             "samples_mainline": int(((edge >= 0) & ~on_ramp).sum()), "samples_ramp": int(on_ramp.sum()),
             "samples_outside_network": int((edge < 0).sum()), "ramps": ramp_stats}
    stats_path.write_text(json.dumps(stats, indent=1))
    return name, stats
