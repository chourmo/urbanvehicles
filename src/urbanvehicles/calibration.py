"""Iterative proportional fitting of many zones at once, with checked margins."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Calibration:
    """Result of :func:`ipf`.

    Attributes
    ----------
    fitted : numpy.ndarray
        Shape (zones, rows, columns). Row margins are exact.
    error : numpy.ndarray
        Per zone, largest gap between a column margin and its target, relative to
        the zone total. A large value means the targets cannot be reached with the
        zeros of the seed.
    iterations : int
        Number of iterations run.
    """

    fitted: np.ndarray
    error: np.ndarray
    iterations: int


def _ratio(target, current):
    return np.divide(target, current, out=np.zeros_like(target), where=current > 0)


def ipf(
    seed: np.ndarray,
    row_totals: np.ndarray,
    column_totals: np.ndarray,
    *,
    tolerance: float = 1e-4,
    max_iter: int = 500,
) -> Calibration:
    """Fit a contingency table to row and column totals in each zone.

    seed is (rows, columns), shared by all zones, or (zones, rows, columns).
    row_totals is (zones, rows) and column_totals (zones, columns). Column
    totals are rescaled to the row total of their zone, which is kept: rows
    are counted objects (dwellings), columns come from another source.

    Zeros of the seed stay zeros. A column target of zero is replaced by a
    negligible value, so that a row allowed only in such columns keeps its
    total. The stop criterion is the gap to the column totals, not the change
    between two iterations.
    """
    rows = np.asarray(row_totals, dtype=np.float64)
    columns = np.asarray(column_totals, dtype=np.float64)
    seed = np.asarray(seed, dtype=np.float64)
    if rows.ndim != 2 or columns.ndim != 2 or len(rows) != len(columns):
        raise ValueError("row_totals and column_totals must be (zones, classes)")
    shape = (len(rows), rows.shape[1], columns.shape[1])
    if seed.shape not in (shape, shape[1:]):
        raise ValueError(f"seed must be {shape[1:]} or {shape}, not {seed.shape}")
    for name, values in (("seed", seed), ("row_totals", rows), ("columns", columns)):
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{name} must be finite and non-negative")

    total = rows.sum(axis=1)
    columns = columns * _ratio(total, columns.sum(axis=1))[:, None]
    columns = np.maximum(columns, 1e-9 * total[:, None])
    table = np.broadcast_to(seed, shape).copy()
    error = np.zeros(len(rows))
    scale = np.where(total > 0, total, 1.0)
    iteration = 0
    while iteration < max_iter:
        iteration += 1
        table *= _ratio(columns, table.sum(axis=1))[:, None, :]
        table *= _ratio(rows, table.sum(axis=2))[:, :, None]
        error = np.abs(table.sum(axis=1) - columns).max(axis=1) / scale
        if not len(error) or error.max() <= tolerance:
            break
    return Calibration(table, error, iteration)
