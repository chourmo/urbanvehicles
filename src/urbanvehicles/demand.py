"""Household car ownership and cars that cannot be parked at home.

Car classes are 0, 1, 2 and 3 cars; garage classes 0, 1, 2 and 3 places.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CLASSES = 4


def _insee(codes) -> pd.Index:
    """Commune codes as five characters, whatever their type."""
    return pd.Index(codes).astype(str).str.zfill(5)


def split_two_plus(
    one: pd.Series,
    two_plus: pd.Series,
    commune: pd.Series,
    fleet: pd.Series,
    *,
    max_extra: float = 0.5,
) -> pd.DataFrame:
    """Split households with two cars or more using the commune car fleet.

    one, two_plus, commune are indexed by zone; fleet is indexed by commune
    code. The cars of the fleet beyond one per one-car household and two per
    other household are third cars, at most max_extra per household with two
    cars or more. Returns the columns two and three, indexed by zone.
    """
    code = _insee(commune.to_numpy())
    fleet = pd.Series(fleet.to_numpy(dtype="float64"), index=_insee(fleet.index))
    if not fleet.index.is_unique:
        raise ValueError("fleet must have one value per commune")
    by_commune = (
        pd.DataFrame({"one": one.to_numpy(), "two_plus": two_plus.to_numpy()}, code)
        .groupby(level=0)
        .sum()
        .astype("float64")
    )
    cars = fleet.reindex(by_commune.index)
    if len(by_commune) and cars.isna().all():
        raise ValueError("no commune of the zones is in the fleet: check the codes")
    if cars.isna().any():
        logger.warning(
            "%d communes without fleet: no third car", int(cars.isna().sum())
        )
    extra = (cars - by_commune.one - 2 * by_commune.two_plus).fillna(0.0)
    extra = extra.clip(lower=0.0, upper=max_extra * by_commune.two_plus)
    share = (extra / by_commune.two_plus.where(by_commune.two_plus > 0)).fillna(0.0)
    three = two_plus.to_numpy(dtype="float64") * share.reindex(code).to_numpy()
    two = two_plus.to_numpy(dtype="float64") - three
    return pd.DataFrame({"two": two, "three": three}, index=one.index)


def garage_classes(dwellings, places) -> np.ndarray:
    """Spread the places of each building evenly over its dwellings.

    Returns (buildings, 4) counts of dwellings with 0, 1, 2 or 3 places.
    Places beyond three per dwelling are ignored.
    """
    dwellings = np.asarray(dwellings, dtype=np.int64)
    places = np.asarray(places, dtype=np.int64)
    if (dwellings < 0).any() or (places < 0).any():
        raise ValueError("dwellings and places must be non-negative")
    places = np.minimum(places, (CLASSES - 1) * dwellings)
    low, rest = np.divmod(places, np.maximum(dwellings, 1))
    result = np.zeros((len(dwellings), CLASSES), dtype=np.int64)
    row = np.arange(len(dwellings))
    result[row, low] = dwellings - rest
    more = rest > 0
    result[row[more], low[more] + 1] = rest[more]
    return result


def draw_households(households, shares, rng: np.random.Generator) -> np.ndarray:
    """Draw the number of cars of each group of households.

    households is (groups,), shares (groups, 4) weights of the car classes.
    Returns (groups, 4) integer counts whose sum is households. Groups without
    any weight must be empty.
    """
    households = np.asarray(households, dtype=np.int64)
    shares = np.asarray(shares, dtype=np.float64)
    total = shares.sum(axis=1)
    empty = total <= 0
    if households[empty].any():
        raise ValueError("households without any possible car class")
    probabilities = np.where(empty[:, None], 1 / CLASSES, shares)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    return rng.multinomial(households, probabilities)


def cars_outside(households_by_cars: np.ndarray, garages) -> np.ndarray:
    """Cars without a place at home.

    households_by_cars is (groups, 4), garages (groups,) is the number of
    places of each household of the group.
    """
    cars = np.arange(CLASSES)
    garages = np.asarray(garages)
    return (households_by_cars * np.maximum(cars - garages[:, None], 0)).sum(axis=1)
