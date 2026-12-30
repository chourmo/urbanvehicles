"""Parking supply from several sources, in a single schema.

A supply table is a GeoDataFrame with the columns places (integer), kind
("private", "street", "car_park"...) and source (name of the dataset).
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

COLUMNS = ["places", "kind", "source", "geometry"]


def private_places(
    premises: pd.DataFrame,
    dwellings: pd.Series,
    *,
    parcel_col: str,
    places_col: str,
    max_per_dwelling: int = 3,
) -> pd.Series:
    """Private places of each parcel, capped by its number of dwellings.

    premises has one row per premises with places; dwellings is indexed by
    parcel. Returns a Series indexed like dwellings.
    """
    places = premises.groupby(parcel_col)[places_col].sum()
    places = places.reindex(dwellings.index).fillna(0).astype("int64")
    return places.clip(upper=max_per_dwelling * dwellings.astype("int64"))


def supply_points(
    data: gpd.GeoDataFrame,
    *,
    places_col: str,
    kind: str,
    source: str,
    crs=None,
) -> gpd.GeoDataFrame:
    """Convert a dataset to the supply schema, one point per object.

    Rows without places or geometry are dropped. Polygons and lines are
    replaced by a point on them.
    """
    if data.crs is None:
        raise ValueError("data must have a CRS")
    frame = data if crs is None else data.to_crs(crs)
    keep = (
        frame.geometry.notna()
        & ~frame.geometry.is_empty
        & (frame[places_col].fillna(0) > 0)
    )
    frame = frame.loc[keep]
    return gpd.GeoDataFrame(
        {
            "places": frame[places_col].to_numpy().astype("int64"),
            "kind": kind,
            "source": source,
        },
        geometry=shapely.point_on_surface(frame.geometry.array),
        crs=frame.crs,
    )[COLUMNS]


def conflate(
    *sources: gpd.GeoDataFrame, max_distance: float, by: list[str] | None = None
) -> gpd.GeoDataFrame:
    """Merge supply tables that may describe the same places.

    Sources are given from the most to the least reliable. An object is
    dropped when an object with the same values of the columns by (the kind by
    default), from a source kept before, is within max_distance (CRS units).
    Objects of one source are never merged.
    """
    if not sources:
        raise ValueError("no source")
    if any(s.crs != sources[0].crs for s in sources):
        raise ValueError("all sources must have the same CRS")
    by = ["kind"] if by is None else list(by)
    result = sources[0]
    for other in sources[1:]:
        new, old = result.sindex.query(
            other.geometry, predicate="dwithin", distance=max_distance
        )
        same = np.ones(len(new), dtype=bool)
        for name in by:
            a, b = other[name].to_numpy()[new], result[name].to_numpy()[old]
            same &= a == b
        keep = np.ones(len(other), dtype=bool)
        keep[new[same]] = False
        result = pd.concat([result, other.loc[keep]], ignore_index=True)
    return gpd.GeoDataFrame(result, geometry="geometry", crs=sources[0].crs)


def add_observed(
    declared: pd.Series, observed: pd.Series, *, how: str = "max"
) -> pd.Series:
    """Combine declared places with cars observed on the same objects.

    A car seen on an orthophoto proves a place, it does not add one: with
    how="max" observations are a floor of the capacity. how="add" is for
    places that the declared source cannot contain.
    """
    seen = observed.reindex(declared.index).fillna(0).astype("int64")
    base = declared.astype("int64")
    if how == "max":
        return pd.Series(
            np.maximum(base.to_numpy(), seen.to_numpy()), index=declared.index
        )
    if how == "add":
        return base + seen
    raise ValueError("how must be 'max' or 'add'")
