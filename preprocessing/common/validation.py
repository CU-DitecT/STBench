import numpy as np


def validate_processed_dataset(
    traffic,
    nodes,
    adjacency,
):
    """
    Validate consistency between traffic tensor and graph.
    """

    if traffic.ndim != 3:
        raise ValueError(
            f"Expected traffic shape (T, N, C), "
            f"got {traffic.shape}"
        )

    T, N, C = traffic.shape

    if N != len(nodes):
        raise ValueError(
            f"Tensor contains {N} nodes but "
            f"nodes.csv contains {len(nodes)}."
        )

    expected_ids = np.arange(N)

    actual_ids = (
        nodes["node_id"]
        .to_numpy(dtype=int)
    )

    if not np.array_equal(
        expected_ids,
        actual_ids
    ):
        raise ValueError(
            "Node IDs must be consecutive 0,...,N-1."
        )

    valid_ids = set(expected_ids.tolist())

    from_ids = set(
        adjacency["from"].astype(int)
    )

    to_ids = set(
        adjacency["to"].astype(int)
    )

    if not from_ids.issubset(valid_ids):
        raise ValueError(
            "Adjacency contains invalid from-node IDs."
        )

    if not to_ids.issubset(valid_ids):
        raise ValueError(
            "Adjacency contains invalid to-node IDs."
        )

    if not np.isfinite(traffic).all():
        raise ValueError(
            "Traffic tensor contains NaN or infinity."
        )

    if (traffic < 0).any():
        raise ValueError(
            "Traffic tensor contains negative vehicle counts."
        )

    print(
        f"Validation passed: "
        f"T={T}, N={N}, C={C}, "
        f"edges={len(adjacency)}"
    )