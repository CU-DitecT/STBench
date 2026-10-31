"""Map matching and road-segment visits.

Samples are matched to directed edges (nearest edge within a distance limit
whose direction agrees with the vehicle heading), localization glitches are
smoothed using the graph topology, and each trip becomes a sequence of visits
with interpolated entry/exit times. The movement between consecutive samples
is also returned as "pieces" for Edie-style aggregation.
"""
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
import shapely

UNMATCHED = -1


@dataclass
class Network:
    geoms: np.ndarray        # shapely LineStrings in a metric CRS
    length: np.ndarray       # metres
    u: np.ndarray            # start node per edge
    v: np.ndarray            # end node per edge
    graph: nx.DiGraph        # node -> node, attributes "edge" and "length"

    @classmethod
    def from_edges(cls, edges):
        """edges: GeoDataFrame in a metric CRS with u, v columns; row = edge id."""
        geoms = edges.geometry.values
        length = shapely.length(geoms)
        graph = nx.DiGraph()
        for index, (u, v, weight) in enumerate(zip(edges.u, edges.v, length)):
            # Keep the shortest parallel edge between the same pair of nodes.
            if not graph.has_edge(u, v) or graph[u][v]["length"] > weight:
                graph.add_edge(u, v, edge=index, length=float(weight))
        return cls(geoms, length, edges.u.values, edges.v.values, graph)

    def connected(self, a, b):
        return self.v[a] == self.u[b]

    def bridge(self, a, b, max_length):
        """Edges strictly between a and b on the shortest path, or None."""
        if self.connected(a, b):
            return []
        try:
            nodes = nx.shortest_path(self.graph, self.v[a], self.u[b], weight="length")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        path = [self.graph[x][y]["edge"] for x, y in zip(nodes[:-1], nodes[1:])]
        if sum(self.length[e] for e in path) > max_length:
            return None
        return path


def headings(x, y, track, half_window):
    """Bearing (deg, 0 = north) from a centred difference within each track,
    forward/back-filled through stops. NaN for tracks that never move."""
    n = len(x)
    index = np.arange(n)
    starts = np.r_[0, np.flatnonzero(np.diff(track)) + 1]
    stops = np.r_[starts[1:], n]
    first = np.repeat(starts, stops - starts)
    last = np.repeat(stops - 1, stops - starts)
    lo = np.maximum(index - half_window, first)
    hi = np.minimum(index + half_window, last)
    dx, dy = x[hi] - x[lo], y[hi] - y[lo]
    bearing = np.degrees(np.arctan2(dx, dy))
    bearing[np.hypot(dx, dy) < 2.0] = np.nan
    series = pd.Series(bearing).groupby(track).ffill()
    return series.groupby(track).bfill().values


def match(points, heading, network, tree, max_distance=20.0, tolerance=45.0, chunk=1_000_000):
    """Nearest edge within max_distance whose local direction is within
    tolerance of the heading; UNMATCHED otherwise."""
    matched = np.full(len(points), UNMATCHED, dtype=np.int64)
    for start in range(0, len(points), chunk):
        stop = min(start + chunk, len(points))
        p_index, e_index = tree.query(points[start:stop], predicate="dwithin",
                                      distance=max_distance)
        geoms, pts = network.geoms[e_index], points[start:stop][p_index]
        distance = shapely.distance(geoms, pts)
        along = shapely.line_locate_point(geoms, pts)
        a = shapely.line_interpolate_point(geoms, np.clip(along - 2, 0, None))
        b = shapely.line_interpolate_point(geoms, np.minimum(along + 2, network.length[e_index]))
        bearing = np.degrees(np.arctan2(shapely.get_x(b) - shapely.get_x(a),
                                        shapely.get_y(b) - shapely.get_y(a)))
        diff = np.abs((heading[start:stop][p_index] - bearing + 180) % 360 - 180)
        keep = diff <= tolerance
        order = np.lexsort((distance[keep], p_index[keep]))
        chosen = np.unique(p_index[keep][order], return_index=True)[1]
        matched[start + p_index[keep][order][chosen]] = e_index[keep][order][chosen]
    return matched


def runs_of(labels):
    """[(label, start, stop)] for consecutive equal labels; stop is exclusive."""
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = np.r_[0, change]
    stops = np.r_[change, len(labels)]
    return [(int(labels[s]), int(s), int(e)) for s, e in zip(starts, stops)]


def _fix_glitches(labels, points, network, min_dwell, stats):
    """One pass over short runs: A-x-A bounces and A-x-B gaps."""
    changed = False
    runs = runs_of(labels)
    for k in range(1, len(runs) - 1):
        label, start, stop = runs[k]
        before, after = runs[k - 1][0], runs[k + 1][0]
        if stop - start > min_dwell or before == UNMATCHED or after == UNMATCHED:
            continue
        if before == after:                                       # A x A -> A
            if label != before:
                labels[start:stop] = before
                stats["bounce"] += 1
                changed = True
        elif label == UNMATCHED or not (
            network.connected(before, label) and network.connected(label, after)
        ):
            if network.connected(before, after) or label == UNMATCHED:
                # A x B: give each sample to the nearer of A and B.
                d_before = shapely.distance(network.geoms[before], points[start:stop])
                d_after = shapely.distance(network.geoms[after], points[start:stop])
                labels[start:stop] = np.where(d_before <= d_after, before, after)
                stats["split"] += 1
                changed = True
    return changed


def _fix_intersections(labels, network, max_relabel, stats):
    """One pass over unconnected neighbours A, B that share a node."""
    changed = False
    runs = runs_of(labels)
    k = 0
    while k < len(runs) - 1:
        (a, a_start, a_stop), (b, b_start, b_stop) = runs[k], runs[k + 1]
        k += 1
        if a == UNMATCHED or b == UNMATCHED or network.connected(a, b):
            continue
        if network.u[a] == network.u[b] and a_stop - a_start <= max_relabel:
            labels[a_start:a_stop] = b      # matched straight ahead, then turned
        elif network.v[a] == network.v[b] and b_stop - b_start <= max_relabel:
            labels[b_start:b_stop] = a      # two approaches converging on one node
        else:
            continue
        stats["intersection"] += 1
        changed = True
        k += 1                              # the next pair overlaps this one
    return changed


def smooth(labels, points, network, min_dwell, stats, max_relabel=None):
    """Remove localization glitches from one track's edge sequence.

    Short runs (<= min_dwell samples) that bounce off and back onto an edge,
    or sit between two connected edges, are folded into their neighbours.
    Unconnected neighbours A, B that leave the same node (the vehicle was
    matched straight ahead before turning) or reach the same node (two
    converging approaches) are joined by relabelling the short run, up to
    max_relabel samples.
    """
    labels = labels.copy()
    max_relabel = 3 * min_dwell if max_relabel is None else max_relabel
    for _ in range(20):
        changed = _fix_glitches(labels, points, network, min_dwell, stats)
        changed |= _fix_intersections(labels, network, max_relabel, stats)
        if not changed:
            break
    return labels


def crossing_time(t0, t1, remaining, entered, inserted_lengths):
    """Times at which the vehicle crosses each boundary between two samples,
    interpolated by distance travelled along the network."""
    pieces = np.r_[max(remaining, 0.0), inserted_lengths, max(entered, 0.0)]
    total = pieces.sum()
    fractions = np.cumsum(pieces[:-1]) / total if total > 0 else np.full(len(pieces) - 1, 0.5)
    return t0 + fractions * (t1 - t0)


def track_visits(track_id, labels, times, points, network, min_dwell=3, bridge_factor=2.0,
                 bridge_slack=20.0, stats=None, max_relabel=None, pieces=None):
    """Smoothed visits for one track: list of dicts.

    If pieces is a list, append (edge, t0, t1, distance, along0, along1)
    arrays describing the vehicle's movement between consecutive samples,
    split at segment boundaries. Distance is progress along the edge;
    along0/along1 are positions along it.
    """
    labels = smooth(labels, points, network, min_dwell, stats, max_relabel)
    matched = labels != UNMATCHED
    if not matched.any():
        return []
    # Unmatched runs at the trip start/end are parking manoeuvres: drop them.
    first, last = np.flatnonzero(matched)[[0, -1]]
    labels, times, points = labels[first:last + 1], times[first:last + 1], points[first:last + 1]
    # Remaining unmatched mid-trip runs (long, or between unconnected edges) break the trip.
    along = np.full(len(labels), np.nan)
    ok = labels != UNMATCHED
    along[ok] = shapely.line_locate_point(network.geoms[labels[ok]], points[ok])

    visits, previous = [], None
    for label, start, stop in runs_of(labels):
        if label == UNMATCHED:
            stats["unmatched_gap"] += 1
            previous = None
            continue
        if pieces is not None and stop - start > 1:
            pieces.append((np.full(stop - start - 1, label), times[start:stop - 1],
                           times[start + 1:stop], np.diff(along[start:stop]),
                           along[start:stop - 1], along[start + 1:stop]))
        visit = {"track": track_id, "edge": label,
                 "t_in": times[start], "t_out": times[stop - 1],
                 "along_in": along[start], "along_out": along[stop - 1],
                 "entry": "start", "exit": "end", "samples": stop - start}
        if previous is not None:
            a, i = previous["edge"], start - 1
            gap = shapely.distance(points[i], points[start])
            path = network.bridge(a, label, max_length=bridge_factor * gap + bridge_slack)
            if path is None:
                stats["jump"] += 1
            else:
                stats["direct" if not path else "bridged"] += 1
                times_cross = crossing_time(
                    times[i], times[start],
                    network.length[a] - previous["along_out"], along[start],
                    network.length[path] if path else np.array([]))
                if pieces is not None:
                    chain = [a, *path, label]
                    starts = np.r_[times[i], times_cross]
                    stops = np.r_[times_cross, times[start]]
                    distance = np.r_[network.length[a] - previous["along_out"],
                                     network.length[path] if path else [], along[start]]
                    along0 = np.r_[previous["along_out"], np.zeros(len(path)), 0.0]
                    along1 = np.r_[network.length[a], network.length[path] if path else [],
                                   along[start]]
                    pieces.append((np.asarray(chain), starts, stops, distance, along0, along1))
                previous["t_out"], previous["exit"] = times_cross[0], "boundary"
                for edge, (t_in, t_out) in zip(path, zip(times_cross[:-1], times_cross[1:])):
                    visits.append({"track": track_id, "edge": edge, "t_in": t_in, "t_out": t_out,
                                   "along_in": 0.0, "along_out": network.length[edge],
                                   "entry": "boundary", "exit": "boundary", "samples": 0})
                visit["t_in"], visit["entry"] = times_cross[-1], "boundary"
        visits.append(visit)
        previous = visit
    return visits
