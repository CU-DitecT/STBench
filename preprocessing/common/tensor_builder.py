import numpy as np
import pandas as pd



def build_vehicle_count_tensor(
    observations: pd.DataFrame,
    num_segments: int,
    road_column: str = "road_id",
    time_column: str = "time",
    frame_rate: int = None,
) -> np.ndarray:
    """
    Construct a frame-level vehicle-count tensor.

    Parameters
    ----------
    observations : pd.DataFrame
        Road-assigned trajectory observations.

    num_segments : int
        Number of road segments.

    road_column : str
        Column containing road-segment IDs.

    time_column : str
        Column containing either timestamps in seconds
        or integer frame indices.

    frame_rate : int or None
        If provided, time_column is interpreted as seconds
        and converted to frame indices.
        If None, time_column is interpreted directly as
        frame indices.

    Returns
    -------
    np.ndarray
        Shape (T, N).
    """

    if observations.empty:
        raise ValueError("Observation DataFrame is empty.")

    if road_column not in observations.columns:
        raise KeyError(
            f"Road column '{road_column}' not found."
        )

    if time_column not in observations.columns:
        raise KeyError(
            f"Time column '{time_column}' not found."
        )

    # Convert timestamps to frame indices when necessary
    if frame_rate is not None:
        frame_indices = np.rint(
            observations[time_column].to_numpy(dtype=float)
            * frame_rate
        ).astype(int)
    else:
        frame_indices = (
            observations[time_column]
            .to_numpy(dtype=int)
        )

    road_ids = (
        observations[road_column]
        .to_numpy(dtype=int)
    )

    time_min = frame_indices.min()
    time_max = frame_indices.max()

    num_timesteps = time_max - time_min + 1

    tensor = np.zeros(
        (num_timesteps, num_segments),
        dtype=np.float32,
    )

    for frame, road_id in zip(
        frame_indices,
        road_ids,
    ):
        if not 0 <= road_id < num_segments:
            raise ValueError(
                f"Invalid road ID {road_id}; "
                f"expected 0 to {num_segments - 1}."
            )

        t = frame - time_min
        tensor[t, road_id] += 1.0

    return tensor