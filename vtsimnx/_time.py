"""Time intervals shared by input serialization and weather calculations."""
import pandas as pd


def uniform_interval(index: pd.DatetimeIndex) -> pd.Timedelta:
    """Return elapsed time without assuming a datetime64 storage unit."""
    if len(index) < 2 or index.hasnans:
        raise ValueError("At least two valid timestamps are required.")
    steps = index[1:] - index[:-1]
    if steps[0] <= pd.Timedelta(0):
        raise ValueError("Index must be strictly increasing.")
    if not (steps == steps[0]).all():
        raise ValueError("Index interval must be constant (時刻の間隔が一定ではありません)。")
    return steps[0]
