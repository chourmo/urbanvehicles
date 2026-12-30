"""Attach parking objects to the arcs of a street network."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely


def _arcs_by_id(streets, id_col, members_col) -> pd.DataFrame:
    """(id, arc) pairs: the own id of each arc and those of its members."""
    own = pd.DataFrame(
        {"id": streets[id_col].to_numpy(), "arc": np.arange(len(streets))}
    )
    if members_col is not None and members_col in streets.columns:
        values = pa.array(streets[members_col])
        if isinstance(values, pa.ChunkedArray):
            values = values.combine_chunks()
        flat = pc.list_flatten(values)
        members = pd.DataFrame(
            {
                "id": pc.struct_field(flat, id_col).to_numpy(zero_copy_only=False),
                "arc": pc.list_parent_indices(values).to_numpy(),
            }
        )
        own = pd.concat([own, members], ignore_index=True)
    own = own.loc[own.id.notna()].drop_duplicates()
    return own.astype({"id": "int64"})


def attach_to_streets(
    objects: gpd.GeoDataFrame,
    streets: gpd.GeoDataFrame,
    *,
    hint: pd.Series | None = None,
    id_col: str = "cleabs",
    members_col: str | None = "troncons",
    max_distance: float | None = None,
) -> pd.DataFrame:
    """Arc of each object, one row per object.

    hint gives the street segment id of objects that have one (an address
    link): the nearest arc having this id, itself or through members_col (the
    grouped segments of urbanstreets), is used. Other objects go to the nearest
    arc within max_distance.

    Returns arc (row position in streets, NA if none), distance and method
    ("id" or "nearest"), indexed like objects. Positions identify arcs: an id
    carried by several arcs is not counted twice.
    """
    if objects.crs != streets.crs:
        raise ValueError("objects and streets must have the same CRS")
    n = len(objects)
    arc = np.full(n, -1, dtype=np.int64)
    distance = np.full(n, np.nan)
    method = np.full(n, None, dtype=object)
    points = objects.geometry.array
    lines = streets.geometry.array

    if hint is not None and n:
        if len(hint) != n:
            raise ValueError("hint must have one value per object")
        wanted = pd.DataFrame({"id": hint.to_numpy(), "object": np.arange(n)})
        wanted = wanted.loc[wanted.id.notna()].astype({"id": "int64"})
        pairs = wanted.merge(_arcs_by_id(streets, id_col, members_col), on="id")
        if len(pairs):
            pairs["distance"] = shapely.distance(
                points[pairs.object.to_numpy()], lines[pairs.arc.to_numpy()]
            )
            pairs = pairs.sort_values(["object", "distance", "arc"])
            pairs = pairs.drop_duplicates("object")
            found = pairs.object.to_numpy()
            arc[found] = pairs.arc.to_numpy()
            distance[found] = pairs.distance.to_numpy()
            method[found] = "id"

    rest = np.flatnonzero((arc < 0) & ~shapely.is_missing(points))
    if len(rest) and len(streets):
        (obj, near), dist = streets.sindex.nearest(
            points[rest],
            return_all=False,
            return_distance=True,
            max_distance=max_distance,
        )
        arc[rest[obj]] = near
        distance[rest[obj]] = dist
        method[rest[obj]] = "nearest"

    return pd.DataFrame(
        {
            "arc": pd.array(np.where(arc < 0, None, arc), dtype="Int64"),
            "distance": distance,
            "method": method,
        },
        index=objects.index,
    )
