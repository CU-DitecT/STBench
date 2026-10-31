"""I-24 MOTION road network in road coordinates: per direction a mainline of
~200 m segments, and every ramp that joins it inside the cameras' view, with
the ramp's designated area (the only place where ramp traffic is counted).

    python -m preprocessing.i24.build_network [--config preprocessing/i24/config.yaml]

Writes network/ramp_areas.csv and network/edges.geojson (committed; rebuilding
them from the raw auxiliary layers, the OSM snapshot and the cached 1 Hz
tracks of all ten days reproduces both files).

- Ramps: the I-24 MOTION ramp_and_landmark_layer (raw_dir/auxiliary_information)
  gives each ramp's start / end milepost (its acceleration or deceleration
  lane). The OSM snapshot network/osm_motorway_links.geojson gives the ramp
  itself: the part of the OSM ramp beyond the through lanes and within the
  cameras' reach (ramps.through_lanes_m - ramps.view_m from the median),
  attached to the landmarks. OSM lines are placed in road coordinates with
  the I-24 MOTION mile_marker_layer (milepost -> position on the centreline).
  Where the trajectories show the ramp's traffic continuing beyond the OSM
  part (OSM curves away faster than the vehicles), the ramp itself is
  extended away from its junction, towards the interchange's cross street
  (over- / underpass landmark), through contiguous 10 m cells whose traffic
  beyond the through lanes is >= ramps.extend_background x the direction's
  level next to ramp-free mainline and >= ramps.extend_share x the ramp's own.
- Designated area: from the landmarks and the ramp itself, beyond the through
  lanes on the ramp's side.
- Junction: where the ramp itself meets the lane / mainline (downstream end of
  the ramp itself for an on-ramp, upstream end for an off-ramp). A ramp is
  kept when its junction lies inside the mainline's extent.
- Mainline: a straight line along the road at the median lateral position of
  the four through lanes, from where the direction's flow first reaches half
  its median level to where it last does (50 m bins); cut at the junctions,
  each part split into equal pieces of about SEGMENT_M.
"""
import argparse
import hashlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import LineString

from preprocessing.pneuma.geo_io import write_geojson
from preprocessing.pneuma.preprocess import load_config

from .prepare import FT, LOCAL, X0_FT, interim_files

MI = 1609.344
SEGMENT_M = 200.0
NETWORK = Path(__file__).parent / "network"
AUX_FILES = {  # I-24 MOTION auxiliary_information (data documentation: github.com/I24-MOTION/I24M_documentation)
    "mile_marker_layer.csv": "80f152207ca6b151741cbb9e68684cec5efbafaa74cfc8cdaef1fd3c9ec38714",
    "ramp_and_landmark_layer.csv": "9b6a5da5de6bae5f0463b30683efee3c3e5fc9861b2e66e38b3a3ddb8f664484",
}
STREETS = {"BR": "Bell Rd", "HH": "Hickory Hollow Pkwy", "OH": "Old Hickory Blvd"}
SIGN = {"WB": -1, "EB": 1}  # direction code; WB travels towards decreasing x
UTM = "EPSG:32616"


def read_aux(raw_dir):
    folder = Path(raw_dir) / "auxiliary_information"
    for name, digest in AUX_FILES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{folder / name} differs from the reference I-24 MOTION auxiliary layer")
    return pd.read_csv(folder / "mile_marker_layer.csv"), pd.read_csv(folder / "ramp_and_landmark_layer.csv")


def road_coordinates(mile, lon, lat):
    """WGS84 points -> (milepost, signed offset from the median, + = westbound
    side), by projection on the mile-marker centreline (piecewise linear)."""
    to_utm = Transformer.from_crs(4326, UTM, always_xy=True)
    mile = mile.sort_values("MM").reset_index(drop=True)
    centre = np.column_stack(to_utm.transform(mile.X_WGS84.values, mile.Y_WGS84.values))
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))]
    xy = np.column_stack(to_utm.transform(np.asarray(lon), np.asarray(lat)))
    s = shapely.line_locate_point(LineString(centre), shapely.points(xy))
    k = np.clip(np.searchsorted(seg, s) - 1, 0, len(seg) - 2)
    w = (s - seg[k]) / (seg[k + 1] - seg[k])
    mm = mile.MM.values[k] + w * (mile.MM.values[k + 1] - mile.MM.values[k])
    tangent = (centre[k + 1] - centre[k]) / (seg[k + 1] - seg[k])[:, None]
    base = centre[k] + w[:, None] * (centre[k + 1] - centre[k])
    left = np.column_stack((-tangent[:, 1], tangent[:, 0]))  # left of eastbound = westbound side
    return mm, np.einsum("ij,ij->i", xy - base, left)


def wide_density(tracks, n_days, inner):
    """Points beyond the through lanes per 10 m cell per day, as a function
    (side, milepost range) -> density."""
    wide = np.abs(tracks["y"]) > inner
    side, mm = np.sign(tracks["y"][wide]), (tracks["x"][wide] / MI)
    order = np.lexsort((mm, side))
    side, mm = side[order], mm[order]
    def density(s, lo, hi):
        a, b = np.searchsorted(side, [s, s + 0.5])
        n = np.searchsorted(mm[a:b], hi) - np.searchsorted(mm[a:b], lo)
        return n / n_days / max((hi - lo) * MI / 10.0, 1.0)
    return density


def ramp_areas(raw_dir, ramps_cfg, density):
    """One row per ramp of the landmark layer: landmarks, ramp itself (OSM,
    extended where the trajectories continue), designated area and junction,
    in mileposts."""
    mile, marks = read_aux(raw_dir)
    background = {d: density(1 if d == "WB" else -1, *ramps_cfg["background_mi"][d]) for d in ("WB", "EB")}
    cell = 10.0 / MI
    inner, outer = ramps_cfg["through_lanes_m"], ramps_cfg["view_m"]
    osm = gpd.read_file(NETWORK / "osm_motorway_links.geojson").to_crs(UTM)
    pts = np.array([np.asarray(g.interpolate(d).coords[0]) for geom in osm.geometry
                    for g in getattr(geom, "geoms", [geom]) for d in np.arange(0, g.length, 5.0)])
    lon, lat = Transformer.from_crs(UTM, 4326, always_xy=True).transform(pts[:, 0], pts[:, 1])
    osm_mm, osm_y = road_coordinates(mile, lon, lat)
    ramps = {}
    for _, r in marks.iterrows():
        name = r["Landmark name"]
        if "pass" in name:            # over- / underpasses
            continue
        key, which = name.rsplit("_", 1)
        ramps.setdefault(key, {"direction": r.Direction})[which] = float(r.MM)
    rows = []
    for key, r in ramps.items():
        direction, street, kind = key.split("_")[:3]
        suffix = f" ({key.split('_')[3]})" if len(key.split("_")) > 3 else ""
        sign = 1 if direction == "wb" else -1                     # side of the road
        travel = -1 if direction == "wb" else 1                   # milepost change along travel
        marks_mm = [r[k] for k in ("start", "end") if k in r]
        lo, hi = min(marks_mm), max(marks_mm)
        near = (np.sign(osm_y) == sign) & (np.abs(osm_y) >= inner) & (np.abs(osm_y) <= outer) \
            & (osm_mm > lo - ramps_cfg["osm_search_mi"]) & (osm_mm < hi + ramps_cfg["osm_search_mi"])
        m = np.sort(osm_mm[near])
        runs = np.split(m, np.flatnonzero(np.diff(m) > ramps_cfg["osm_gap_mi"]) + 1) if len(m) else []
        best = min(runs, key=lambda run: max(0.0, run[0] - hi, lo - run[-1]), default=None)
        if best is None or max(0.0, best[0] - hi, lo - best[-1]) >= ramps_cfg["osm_attach_mi"]:
            raise ValueError(f"no OSM ramp found next to the landmarks of {key}")
        osm = (round(float(best[0]), 4), round(float(best[-1]), 4))
        # junction: downstream end of the ramp itself (on-ramp) / upstream end (off-ramp), in travel order
        downstream = osm[1] if travel > 0 else osm[0]
        upstream = osm[0] if travel > 0 else osm[1]
        # extend the far end (away from the junction) towards the cross street while traffic continues
        far_dir = travel if kind == "off" else -travel
        far = osm[1] if far_dir > 0 else osm[0]
        cross = marks[(marks.Direction == direction) & marks["Landmark name"].str.startswith(f"{direction}_{street}_")
                      & marks["Landmark name"].str.contains("pass")].MM
        need = max(ramps_cfg["extend_background"] * background[direction.upper()],
                   ramps_cfg["extend_share"] * density(sign, *osm))
        while len(cross) and (float(cross.iloc[0]) - (far + far_dir * cell)) * far_dir >= 0 \
                and density(sign, *sorted((far, far + far_dir * cell))) >= need:
            far += far_dir * cell
        itself = tuple(sorted((osm[0] if far_dir > 0 else round(far, 4), round(far, 4) if far_dir > 0 else osm[1])))
        rows.append({"ramp": key, "direction": direction.upper(), "kind": kind,
                     "name": f"{direction.upper()} {kind}-ramp {STREETS[street]}{suffix}",
                     "landmark_start": r.get("start"), "landmark_end": r.get("end"),
                     "osm_from": osm[0], "osm_to": osm[1], "ramp_from": itself[0], "ramp_to": itself[1],
                     "area_from": round(min(lo, itself[0]), 4), "area_to": round(max(hi, itself[1]), 4),
                     "junction_mi": downstream if kind == "on" else upstream})
    return pd.DataFrame(rows).sort_values(["direction", "junction_mi"], ascending=[False, False]).reset_index(drop=True)


def load_tracks(interim_dir, recordings):
    parts = {k: [] for k in ("track", "x", "y", "lane")}
    for offset, name in enumerate(recordings):
        d = np.load(interim_files(interim_dir, name)[0])
        parts["track"].append(d["track"].astype(np.int64) + offset * 10_000_000)
        parts["x"].append(d["x_ft"] * FT)
        parts["y"].append(d["y_ft"] * FT)
        parts["lane"].append(d["lane"])
    return {k: np.concatenate(v) for k, v in parts.items()}


def build(tracks, areas, through_lanes_m, ramp_lateral_m):
    track, x, y, lane = tracks["track"], tracks["x"], tracks["y"], tracks["lane"]
    same = track[1:] == track[:-1]
    ay = np.abs(y)
    rows, geoms = [], []
    next_node = 0
    areas = areas.assign(kept=False)
    for dname, sgn in SIGN.items():
        # mainline extent and lateral position
        m = same & (lane[1:] == sgn)
        dx, xm = np.abs(np.diff(x))[m], ((x[1:] + x[:-1]) / 2)[m]
        flow = pd.Series(dx).groupby(np.floor(xm / 50).astype(int)).sum()
        busy = flow.index[flow >= 0.5 * flow.median()]
        x_start, x_end = busy.min() * 50.0, (busy.max() + 1) * 50.0
        y_main = float(np.median(y[(np.sign(lane) == sgn) & (ay <= through_lanes_m)]))  # signed side
        mine = (areas.direction == dname).values
        inside = ((areas.junction_mi * MI > x_start) & (areas.junction_mi * MI < x_end)).values
        areas.loc[mine & inside, "kept"] = True
        ramps = areas[mine & inside]
        # travel order along x: WB decreasing
        order = (lambda v: -v) if sgn < 0 else (lambda v: v)
        junctions = {round(j * MI, 1) for j in ramps.junction_mi}
        breaks = sorted({x_start, x_end, *junctions}, key=order)
        pieces = []  # (from, to, section): sections are the parts between junctions
        for section, (a, b) in enumerate(zip(breaks[:-1], breaks[1:])):
            n = max(1, round(abs(b - a) / SEGMENT_M))
            pieces += [(a + (b - a) * i / n, b if i == n - 1 else a + (b - a) * (i + 1) / n, section)
                       for i in range(n)]
        node_at = {}
        for i, (a, b, section) in enumerate(pieces):
            u = node_at.setdefault(round(a, 1), next_node + len(node_at))
            v = node_at.setdefault(round(b, 1), next_node + len(node_at))
            rows.append({"name": f"{dname} {i + 1:02d}", "highway": f"{dname}_main", "direction": dname,
                         "u": u, "v": v, "from_mi": round(a / MI, 4), "to_mi": round(b / MI, 4),
                         "section": f"{dname}-{section}", "ramp": ""})
            geoms.append(LineString([(a - X0_FT * FT, y_main), (b - X0_FT * FT, y_main)]))
        next_node += len(node_at)
        # ramps: the designated area, along the road beyond the through lanes, in travel order
        for _, r in ramps.iterrows():
            a, b = (r.area_from, r.area_to) if sgn > 0 else (r.area_to, r.area_from)
            far_node = next_node
            next_node += 1
            junction_node = node_at[round(r.junction_mi * MI, 1)]
            u, v = (far_node, junction_node) if r.kind == "on" else (junction_node, far_node)
            rows.append({"name": r["name"], "highway": f"{dname}_ramp", "direction": dname, "u": u, "v": v,
                         "from_mi": round(a, 4), "to_mi": round(b, 4), "section": f"{dname}-{r.ramp}",
                         "ramp": r.ramp})
            lateral = np.sign(y_main) * ramp_lateral_m
            geoms.append(LineString([(a * MI - X0_FT * FT, lateral), (b * MI - X0_FT * FT, lateral)]))
    edges = gpd.GeoDataFrame(rows, geometry=geoms, crs=LOCAL)
    edges.insert(0, "edge_id", np.arange(len(edges)))
    edges["key"] = 0
    return edges, areas


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="preprocessing/i24/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    ramps_cfg = config["ramps"]
    tracks = load_tracks(config["paths"]["interim_dir"], list(config["recordings"]))
    density = wide_density(tracks, len(config["recordings"]), ramps_cfg["through_lanes_m"])
    areas = ramp_areas(config["paths"]["raw_dir"], ramps_cfg, density)
    edges, areas = build(tracks, areas, ramps_cfg["through_lanes_m"],
                         (ramps_cfg["through_lanes_m"] + ramps_cfg["view_m"]) / 2)
    areas.to_csv(NETWORK / "ramp_areas.csv", index=False)
    write_geojson(edges, NETWORK / "edges.geojson", "edges")
    pd.set_option("display.width", 200)
    print(areas.to_string(index=False))
    lengths = edges.to_crs(LOCAL).length
    print(pd.DataFrame({"edge": edges.edge_id, "name": edges["name"], "u": edges.u, "v": edges.v,
                        "from_mi": edges.from_mi, "to_mi": edges.to_mi, "section": edges.section,
                        "length_m": lengths.round(1)}).to_string(index=False))


if __name__ == "__main__":
    main()
