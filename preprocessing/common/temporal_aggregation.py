import numpy as np


def temporal_mean_aggregation(
    tensor: np.ndarray,
    frame_rate: int,
    interval_seconds: int,
) -> np.ndarray:
    """
    Aggregate a high-frequency traffic tensor by taking the temporal mean.

    Parameters
    ----------
    tensor : np.ndarray
        Shape (T, N) or (T, N, C).

    frame_rate : int
        Number of raw observations per second.

    interval_seconds : int
        Length of each aggregation interval in seconds.

    Returns
    -------
    np.ndarray
        Aggregated tensor.
    """

    if tensor.ndim not in (2, 3):
        raise ValueError(
            f"Expected tensor with 2 or 3 dimensions, got {tensor.shape}"
        )

    step = frame_rate * interval_seconds

    if step <= 0:
        raise ValueError("frame_rate and interval_seconds must be positive.")

    # Remove incomplete final interval
    trim_length = (tensor.shape[0] // step) * step

    if trim_length == 0:
        raise ValueError(
            "Tensor is shorter than one aggregation interval."
        )

    tensor = tensor[:trim_length]

    if tensor.ndim == 2:
        # (T, N) -> (T_new, step, N)
        tensor = tensor.reshape(
            -1,
            step,
            tensor.shape[1]
        )

    else:
        # (T, N, C) -> (T_new, step, N, C)
        tensor = tensor.reshape(
            -1,
            step,
            tensor.shape[1],
            tensor.shape[2]
        )

    return tensor.mean(axis=1)