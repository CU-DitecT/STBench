"""Node2Vec spatial embedding for GMAN.

Follows the node2vec step of the GMAN reference implementation: directed walks with
p=2, q=1 and the edge distance as transition weight, 100 walks of length 80
per node, skip-gram Word2Vec with 64 dimensions, window 10, 5 epochs. Seeds
and a single Word2Vec worker make the output reproducible. Nodes without any
edge still get an embedding.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import networkx as nx
import numpy as np


def _alias_setup(probs):
    count = len(probs)
    q = np.zeros(count)
    j = np.zeros(count, dtype=np.int32)
    smaller, larger = [], []
    for index, prob in enumerate(probs):
        q[index] = count * prob
        (smaller if q[index] < 1.0 else larger).append(index)
    while smaller and larger:
        small, large = smaller.pop(), larger.pop()
        j[small] = large
        q[large] = q[large] + q[small] - 1.0
        (smaller if q[large] < 1.0 else larger).append(large)
    return j, q


def _alias_draw(j, q, rng):
    index = int(np.floor(rng.random() * len(j)))
    return index if rng.random() < q[index] else j[index]


def _walks(graph, p, q, num_walks, walk_length, rng, py_rng):
    alias_nodes, alias_edges = {}, {}
    for node in graph.nodes():
        weights = [graph[node][nbr].get("weight", 1.0) for nbr in sorted(graph.neighbors(node))]
        if weights and sum(weights) > 0:
            alias_nodes[node] = _alias_setup([w / sum(weights) for w in weights])
    for src, dst in graph.edges():
        probs = []
        for nbr in sorted(graph.neighbors(dst)):
            weight = graph[dst][nbr].get("weight", 1.0)
            probs.append(weight / p if nbr == src else weight if graph.has_edge(nbr, src) else weight / q)
        if probs and sum(probs) > 0:
            alias_edges[(src, dst)] = _alias_setup([w / sum(probs) for w in probs])
    walks, nodes = [], list(graph.nodes())
    for _ in range(num_walks):
        py_rng.shuffle(nodes)
        for start in nodes:
            walk = [start]
            while len(walk) < walk_length:
                neighbors = sorted(graph.neighbors(walk[-1]))
                if not neighbors:
                    break
                table = alias_nodes.get(walk[-1]) if len(walk) == 1 else alias_edges.get((walk[-2], walk[-1]))
                walk.append(neighbors[_alias_draw(*table, rng)] if table else py_rng.choice(neighbors))
            walks.append(walk)
    return walks


def spatial_embedding(adjacency: str | Path, num_nodes: int, output: str | Path,
                      dimensions: int = 64, num_walks: int = 100, walk_length: int = 80,
                      p: float = 2.0, q: float = 1.0, window: int = 10, epochs: int = 5,
                      seed: int = 0) -> Path:
    """Write a word2vec-format embedding (header "nodes dims") for nodes 0..N-1."""
    from gensim.models import Word2Vec

    graph = nx.DiGraph()
    graph.add_nodes_from(range(num_nodes))
    with Path(adjacency).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            graph.add_edge(int(row["from"]), int(row["to"]), weight=float(row.get("distance") or 1.0))
    rng, py_rng = np.random.default_rng(seed), random.Random(seed)
    walks = _walks(graph, p, q, num_walks, walk_length, rng, py_rng)
    model = Word2Vec(sentences=[list(map(str, walk)) for walk in walks], vector_size=dimensions,
                     window=window, min_count=0, sg=1, workers=1, epochs=epochs, seed=seed)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        stream.write(f"{num_nodes} {dimensions}\n")
        for node in range(num_nodes):
            vector = model.wv[str(node)]
            stream.write(f"{node} " + " ".join(f"{value:.8f}" for value in vector) + "\n")
    return output
