"""Distance-based allocation of parking demand to available spaces."""

from numbers import Integral, Real

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pandas.api.types import is_bool_dtype, is_float_dtype, is_integer_dtype


def _counts(frame: gpd.GeoDataFrame, column: str) -> np.ndarray:
    values = frame[column]
    if (
        is_bool_dtype(values.dtype)
        or not (is_integer_dtype(values.dtype) or is_float_dtype(values.dtype))
        or values.isna().any()
    ):
        raise ValueError(f"{column!r} must contain non-negative integer counts")
    if is_float_dtype(values.dtype):
        floats = values.to_numpy(dtype=np.float64)
        if (
            not np.isfinite(floats).all()
            or (floats < 0).any()
            or (floats >= 2**63).any()
            or (floats != np.floor(floats)).any()
        ):
            raise ValueError(f"{column!r} must contain non-negative integer counts")
    elif (values < 0).any() or (values > np.iinfo(np.int64).max).any():
        raise ValueError(f"{column!r} contains a count outside the int64 range")
    return values.to_numpy(dtype=np.int64, copy=True)


def _prepare_matches(
    demand, supply, demand_col, capacity_col, max_distance, max_candidates, batch_size
):
    if not isinstance(demand, gpd.GeoDataFrame) or not isinstance(
        supply, gpd.GeoDataFrame
    ):
        raise TypeError("demand and supply must be GeoDataFrames")
    if demand.crs is None or supply.crs is None or demand.crs != supply.crs:
        raise ValueError("demand and supply must have the same defined CRS")
    if not demand.crs.is_projected:
        raise ValueError("the CRS must be projected for planar distance")
    if (
        isinstance(max_distance, (bool, np.bool_))
        or not isinstance(max_distance, Real)
        or not np.isfinite(max_distance)
        or max_distance < 0
    ):
        raise ValueError("max_distance must be finite and non-negative")
    for name, value in (("max_candidates", max_candidates), ("batch_size", batch_size)):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral)
            or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    for name, frame in (("demand", demand), ("supply", supply)):
        geom = frame.geometry
        if (
            geom.isna().any()
            or geom.is_empty.any()
            or not geom.is_valid.all()
            or not np.isfinite(shapely.bounds(geom.array)).all()
        ):
            raise ValueError(f"{name} must contain valid, nonempty finite geometries")

    unmet = _counts(demand, demand_col)
    unused = _counts(supply, capacity_col)
    if sum(map(int, unmet)) > np.iinfo(np.int64).max:
        raise ValueError("total demand exceeds the int64 range")

    active_demand = np.flatnonzero(unmet)
    active_supply = np.flatnonzero(unused)
    demand_edges, supply_edges, distances = [], [], []
    if len(active_supply):
        index = supply.geometry.iloc[active_supply].sindex
        for start in range(0, len(active_demand), batch_size):
            batch = active_demand[start : start + batch_size]
            pairs = index.query(
                demand.geometry.iloc[batch], predicate="dwithin", distance=max_distance
            )
            if pairs.shape[1] == 0:
                continue
            d = batch[pairs[0]]
            s = active_supply[pairs[1]]
            dist = shapely.distance(demand.geometry.array[d], supply.geometry.array[s])
            order = np.lexsort((s, dist, d))
            d, s, dist = d[order], s[order], dist[order]
            starts = np.maximum.accumulate(
                np.where(np.r_[True, d[1:] != d[:-1]], np.arange(len(d)), 0)
            )
            keep = np.arange(len(d)) - starts < max_candidates
            demand_edges.append(d[keep])
            supply_edges.append(s[keep])
            distances.append(dist[keep])

    if demand_edges:
        return (
            unmet,
            unused,
            np.concatenate(demand_edges),
            np.concatenate(supply_edges),
            np.concatenate(distances),
        )
    return (
        unmet,
        unused,
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
        np.array([], dtype=np.float64),
    )


def _allocation_frame(allocations):
    if allocations:
        return pd.concat(allocations, ignore_index=True)
    return pd.DataFrame(
        {
            "demand_pos": pd.Series(dtype="int64"),
            "supply_pos": pd.Series(dtype="int64"),
            "distance": pd.Series(dtype="float64"),
            "count": pd.Series(dtype="int64"),
        }
    )


def match_supply_demand(
    demand: gpd.GeoDataFrame,
    supply: gpd.GeoDataFrame,
    *,
    demand_col: str,
    capacity_col: str,
    max_distance: float,
    max_candidates: int = 32,
    batch_size: int = 512,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Allocate integer demand to nearby supply using a nearest-first heuristic.

    Both inputs must have valid, nonempty geometries in the same projected CRS.
    Distance is the shortest planar distance between geometries, in CRS units;
    the threshold is inclusive. Counts must be non-negative integers.

    At most ``max_candidates`` closest supply rows are considered per demand row.
    Proposals compete for each supply in distance order, with demand row position
    breaking ties. This heuristic does not guarantee a maximum allocation or
    minimum total distance. Batching limits query size, but a dense query can
    still produce many temporary pairs.

    Returns an allocation DataFrame with integer ``demand_pos``, ``supply_pos``,
    ``count`` and floating-point ``distance``, followed by int64 arrays of unmet
    demand and unused supply in input row order. Positions are zero-based, even
    when input indices are duplicated.
    """
    unmet, unused, d, s, dist = _prepare_matches(
        demand,
        supply,
        demand_col,
        capacity_col,
        max_distance,
        max_candidates,
        batch_size,
    )
    allocations = []
    if len(d):
        for _ in range(max_candidates):
            eligible = np.flatnonzero((unmet[d] > 0) & (unused[s] > 0))
            if not len(eligible):
                break
            eligible = eligible[np.r_[True, d[eligible[1:]] != d[eligible[:-1]]]]
            order = np.lexsort((d[eligible], dist[eligible], s[eligible]))
            chosen = eligible[order]
            chosen_d, chosen_s = d[chosen], s[chosen]
            requested = unmet[chosen_d]
            cumulative = np.cumsum(requested, dtype=np.int64)
            group_start = np.maximum.accumulate(
                np.where(
                    np.r_[True, chosen_s[1:] != chosen_s[:-1]],
                    np.arange(len(chosen_s)),
                    0,
                )
            )
            before = cumulative - requested
            offset = before[group_start]
            allocated = np.minimum(cumulative - offset, unused[chosen_s]) - np.minimum(
                before - offset, unused[chosen_s]
            )
            positive = allocated > 0
            allocations.append(
                pd.DataFrame(
                    {
                        "demand_pos": chosen_d[positive],
                        "supply_pos": chosen_s[positive],
                        "distance": dist[chosen][positive],
                        "count": allocated[positive],
                    }
                )
            )
            unmet[chosen_d] -= allocated
            np.add.at(unused, chosen_s, -allocated)

    return _allocation_frame(allocations), unmet, unused


def _proportional_allocations(supply_pos, requested, unused, rng):
    """Randomized systematic rounding of proportional shares within each supply."""
    starts = np.flatnonzero(np.r_[True, supply_pos[1:] != supply_pos[:-1]])
    ends = np.r_[starts[1:] - 1, len(supply_pos) - 1]
    cumulative = np.cumsum(requested, dtype=np.int64)
    before = cumulative - requested
    group = np.cumsum(np.r_[True, supply_pos[1:] != supply_pos[:-1]]) - 1
    offset = before[starts]
    totals = cumulative[ends] - offset
    capacities = unused[supply_pos[starts]]
    contested = capacities < totals
    allocated = requested.copy()
    if not contested.any():
        return allocated

    random_offset = np.zeros(len(starts), dtype=np.int64)
    random_offset[contested] = rng.integers(0, totals[contested])
    mask = contested[group]
    # Object arithmetic is needed only for groups whose products can overflow int64.
    for use_object in (False, True):
        selected = mask & ((totals[group] > 3_000_000_000) == use_object)
        if not selected.any():
            continue
        g = group[selected]
        dtype = object if use_object else np.int64
        cap = capacities[g].astype(dtype)
        total = totals[g].astype(dtype)
        draw = random_offset[g].astype(dtype)
        end = (cumulative[selected] - offset[g]).astype(dtype)
        start = (before[selected] - offset[g]).astype(dtype)
        allocated[selected] = (cap * end + draw) // total - (
            cap * start + draw
        ) // total
    return allocated


def match_supply_demand_probabilistic(
    demand: gpd.GeoDataFrame,
    supply: gpd.GeoDataFrame,
    *,
    demand_col: str,
    capacity_col: str,
    max_distance: float,
    distance_scale: float,
    max_candidates: int = 32,
    batch_size: int = 512,
    seed: int | None = None,
) -> pd.DataFrame:
    """Allocate demand probabilistically by distance and remaining capacity.

    Each unit of unmet demand selects among its available candidates with weight
    ``remaining_capacity * exp(-distance / distance_scale)``. ``distance_scale``
    must be positive and uses CRS units. Proposals exceeding a supply's capacity
    are allocated proportionally, using randomized systematic integer rounding.
    Rejected demand is resampled against remaining capacity in later rounds.

    The CRS, geometry, count, candidate limit and batching conventions are the
    same as for :func:`match_supply_demand`. Both input indices must be unique.
    Returns an allocation DataFrame with ``demand_index`` and ``supply_index``
    containing the original index labels, plus ``distance`` and integer ``count``.
    Allocation rows for the same demand/supply pair are combined. Unmet demand
    and unused supply can be computed by subtracting grouped allocation counts
    from the corresponding input counts, including rows with no allocations.

    This heuristic does not guarantee a maximum allocation; the candidate limit
    can leave feasible demand unmet. Use ``seed`` for reproducible results.
    Weighted sampling is performed on aggregated counts without expanding demand
    into individual rows. Its weight arrays require O(demand rows with candidates
    * max_candidates) memory, in addition to the spatial query's temporary pairs.
    """
    if (
        isinstance(distance_scale, (bool, np.bool_))
        or not isinstance(distance_scale, Real)
        or not np.isfinite(distance_scale)
        or distance_scale <= 0
    ):
        raise ValueError("distance_scale must be finite and positive")
    if not isinstance(demand, gpd.GeoDataFrame) or not isinstance(
        supply, gpd.GeoDataFrame
    ):
        raise TypeError("demand and supply must be GeoDataFrames")
    if not demand.index.is_unique:
        raise ValueError("demand index must be unique")
    if not supply.index.is_unique:
        raise ValueError("supply index must be unique")
    rng = np.random.default_rng(seed)
    unmet, unused, d, s, dist = _prepare_matches(
        demand,
        supply,
        demand_col,
        capacity_col,
        max_distance,
        max_candidates,
        batch_size,
    )
    allocations = []
    if len(d):
        starts = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
        group = np.cumsum(np.r_[True, d[1:] != d[:-1]]) - 1
        rank = np.arange(len(d)) - starts[group]
        indices_by_rank = [np.flatnonzero(rank == i) for i in range(rank.max() + 1)]
        demand_rows = d[starts]
        for _ in range(max_candidates):
            eligible = (unmet[d] > 0) & (unused[s] > 0)
            if not eligible.any():
                break
            nearest = np.minimum.reduceat(np.where(eligible, dist, np.inf), starts)
            weights = np.zeros((len(starts), len(indices_by_rank)), dtype=np.float64)
            with np.errstate(over="ignore", under="ignore"):
                weights[group[eligible], rank[eligible]] = (
                    np.exp(
                        -(dist[eligible] - nearest[group[eligible]]) / distance_scale
                    )
                    * unused[s[eligible]]
                )
            tail = np.cumsum(weights[:, ::-1], axis=1)[:, ::-1]
            remaining = unmet[demand_rows].copy()
            proposals = np.zeros(len(d), dtype=np.int64)
            for col, indices in enumerate(indices_by_rank):
                rows = group[indices]
                positive = (weights[rows, col] > 0) & (remaining[rows] > 0)
                indices, rows = indices[positive], rows[positive]
                if len(indices):
                    probability = np.clip(weights[rows, col] / tail[rows, col], 0, 1)
                    draw = rng.binomial(remaining[rows], probability)
                    proposals[indices] = draw
                    remaining[rows] -= draw

            chosen = np.flatnonzero(proposals)
            order = np.lexsort((d[chosen], s[chosen]))
            chosen = chosen[order]
            chosen_d, chosen_s = d[chosen], s[chosen]
            allocated = _proportional_allocations(
                chosen_s, proposals[chosen], unused, rng
            )
            positive = allocated > 0
            allocations.append(
                pd.DataFrame(
                    {
                        "demand_pos": chosen_d[positive],
                        "supply_pos": chosen_s[positive],
                        "distance": dist[chosen][positive],
                        "count": allocated[positive],
                    }
                )
            )
            np.add.at(unmet, chosen_d, -allocated)
            np.add.at(unused, chosen_s, -allocated)

    result = _allocation_frame(allocations)
    if len(result):
        result = result.groupby(
            ["demand_pos", "supply_pos", "distance"], sort=False, as_index=False
        )["count"].sum()
    result["demand_pos"] = demand.index.take(result["demand_pos"].to_numpy())
    result["supply_pos"] = supply.index.take(result["supply_pos"].to_numpy())
    result = result.rename(
        columns={"demand_pos": "demand_index", "supply_pos": "supply_index"}
    )
    return result
