import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, box

import urbanvehicles as up

CRS = "EPSG:2154"


def test_private_places_are_capped():
    premises = pd.DataFrame({"parcel": ["a", "a", "b"], "n": [4, 4, 1]})
    dwellings = pd.Series([2, 1, 3], ["a", "b", "c"])
    result = up.private_places(premises, dwellings, parcel_col="parcel", places_col="n")
    assert result.to_dict() == {"a": 6, "b": 1, "c": 0}


def supply(places, points, source, kind="car_park"):
    data = gpd.GeoDataFrame({"n": places}, geometry=points, crs=CRS)
    return up.supply_points(data, places_col="n", kind=kind, source=source)


def test_conflate_keeps_the_first_source():
    city = supply([100], [Point(0, 0)], "city")
    other = supply([90, 40], [Point(5, 0), Point(200, 0)], "other")
    street = supply([2], [Point(1, 0)], "survey", kind="street")
    result = up.conflate(city, other, street, max_distance=30)
    assert result.places.tolist() == [100, 40, 2]
    assert result.source.tolist() == ["city", "other", "survey"]


def test_observed_cars_are_a_floor_by_default():
    declared = pd.Series([10, 0, 3], ["a", "b", "c"])
    seen = pd.Series([4, 7], ["a", "b"])
    assert up.add_observed(declared, seen).tolist() == [10, 7, 3]
    assert up.add_observed(declared, seen, how="add").tolist() == [14, 7, 3]


def test_detections_on_the_carriageway_are_ignored():
    cars = gpd.GeoDataFrame(
        geometry=[Point(1, 1), Point(2, 2), Point(5, 5), Point(50, 50)], crs=CRS
    )
    zones = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10), box(0, 0, 3, 3)], crs=CRS)
    road = gpd.GeoDataFrame(geometry=[box(4, 4, 6, 6)], crs=CRS)
    result = up.count_detections(cars, zones, exclude=road)
    assert result.sum() == 2


def test_attach_uses_grouped_segments_then_nearest():
    members = [[{"cleabs": 7}], None, None]
    streets = gpd.GeoDataFrame(
        {"cleabs": [1, 2, 2], "troncons": members},
        geometry=[
            LineString([(0, 0), (10, 0)]),
            LineString([(0, 10), (10, 10)]),
            LineString([(0, 30), (10, 30)]),
        ],
        crs=CRS,
    )
    objects = gpd.GeoDataFrame(
        geometry=[Point(5, 9), Point(5, 28), Point(5, 11), Point(500, 0)],
        crs=CRS,
    )
    hint = pd.Series([7, 2, None, None], dtype="Int64")
    result = up.attach_to_streets(objects, streets, hint=hint, max_distance=50)
    assert result.arc.tolist() == [0, 2, 1, pd.NA]
    assert result.method.tolist()[:3] == ["id", "id", "nearest"]
    np.testing.assert_allclose(result.distance[:3], [9, 2, 1])
