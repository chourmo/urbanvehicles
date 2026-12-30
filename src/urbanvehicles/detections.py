"""Cars detected on imagery. The detection itself is not part of the library yet:
any tool giving one geometry per car can be used."""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely


def count_detections(
    detections: gpd.GeoDataFrame,
    zones: gpd.GeoDataFrame,
    *,
    exclude: gpd.GeoDataFrame | None = None,
) -> pd.Series:
    """Number of detected cars in each zone (parcel, car park).

    A car is counted once, in one zone containing its centre. Cars whose
    centre is in exclude (carriageways: moving traffic) are ignored.
    """
    for other in (zones, exclude):
        if other is not None and other.crs != detections.crs:
            raise ValueError("all layers must have the same CRS")
    centres = shapely.centroid(detections.geometry.array)
    if exclude is not None and len(exclude):
        inside = exclude.sindex.query(centres, predicate="intersects")[0]
        keep = np.ones(len(centres), dtype=bool)
        keep[inside] = False
        centres = centres[keep]
    car, zone = zones.sindex.query(centres, predicate="intersects")
    first = np.unique(car, return_index=True)[1]
    counts = np.bincount(zone[first], minlength=len(zones))
    return pd.Series(counts, index=zones.index, name="cars")
