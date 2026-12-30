"""Parking objects from small synthetic tables."""

import json

import geopandas as gpd
import pandas as pd
import pytest
from shapely import LineString, Point, box

import urbanvehicles as uv
from urbanvehicles.parking import COLUMNS


def osm(*rows):
    """Table shaped as urbandata_fr.read_osm, here in Lambert 93."""
    return gpd.GeoDataFrame(
        {
            "osm_type": ["way"] * len(rows),
            "osm_id": range(1, len(rows) + 1),
            "tags": [json.dumps(tags) for tags, _ in rows],
        },
        geometry=[g for _, g in rows],
        crs=2154,
    )


@pytest.fixture
def raw():
    space = {"amenity": "parking_space"}
    return osm(
        ({"amenity": "parking", "access": "yes", "capacity": "40"}, box(0, 0, 40, 20)),
        ({"amenity": "parking", "access": "private"}, box(100, 0, 140, 20)),
        ({"amenity": "parking", "fee": "no", "name": "Gare"}, box(200, 0, 240, 20)),
        ({"amenity": "parking", "parking": "lane"}, box(300, 0, 340, 2)),
        (space, box(1, 1, 3, 6)),
        (space | {"capacity": "2"}, box(4, 1, 8, 6)),
        (space | {"access": "private"}, Point(500, 0)),
        ({"amenity": "parking_entrance", "capacity": "9"}, Point(43, 10)),
        ({"amenity": "parking_entrance", "parking": "underground"}, Point(700, 0)),
        ({"amenity": "bicycle_parking", "capacity": "8"}, LineString([(1, 1), (5, 1)])),
        ({"amenity": "cafe"}, Point(0, 0)),
    )


def test_from_osm(raw):
    parking = uv.Parking.from_osm(raw)
    data = parking.data.set_index("id")
    assert list(parking.data.columns) == [*COLUMNS, "geometry"]
    # the spaces and the entrance of the first car park are removed, not the others
    assert list(data.index) == [f"way/{i}" for i in (1, 2, 3, 4, 7, 9, 10)]
    assert data["kind"].tolist() == [
        "car_park",
        "car_park",
        "car_park",
        "street",
        "space",
        "entrance",
        "car_park",
    ]
    first = data.loc["way/1"]
    assert first["places"] == 40 and first["spaces"] == 3
    assert first["access"] == "public" and pd.isna(data.loc["way/3", "access"])
    assert not data.loc["way/3", "paid"] and pd.isna(first["paid"])
    assert pd.isna(data.loc["way/2", "places"]) and pd.isna(first["places_disabled"])
    assert data.loc["way/7", "places"] == 1 and pd.isna(data.loc["way/9", "places"])
    assert data.loc["way/10", "vehicle"] == "bicycle"
    assert parking.data.attrs["provenance"]["producer"]["name"] == "urbanvehicles"


def test_from_osm_reads_odd_values():
    tags = {"amenity": "parking", "capacity": "about 20", "access": "strange"}
    more = {"amenity": "parking", "capacity:disabled": "no", "park_ride": "bus"}
    data = uv.Parking.from_osm(osm((tags, Point(0, 0)), (more, Point(9, 9)))).data
    assert pd.isna(data["places"][0]) and pd.isna(data["access"][0])
    assert data["places_disabled"][1] == 0 and data["park_ride"][1]


def test_space_in_two_car_parks_is_counted_once():
    park = {"amenity": "parking"}
    parking = uv.Parking.from_osm(
        osm(
            (park, box(0, 0, 100, 100)),
            (park, box(0, 0, 10, 10)),
            ({"amenity": "parking_space"}, box(1, 1, 2, 2)),
        )
    )
    assert parking.data["spaces"].fillna(0).tolist() == [0, 1]


def test_from_osm_empty_and_wrong_input(raw):
    assert len(uv.Parking.from_osm(raw.iloc[:0])) == 0
    with pytest.raises(ValueError, match="missing columns"):
        uv.Parking.from_osm(raw.drop(columns="tags"))
    with pytest.raises(ValueError, match="projected"):
        uv.Parking.from_osm(raw, crs=4326)


def test_land_keeps_the_public_car_parks_out(raw):
    parking = uv.Parking.from_osm(raw)
    assert [g.bounds[0] for g in parking.land()] == [100]
    assert [g.bounds[0] for g in parking.land(unknown=True)] == [100, 200]
    assert [g.bounds[0] for g in parking.land("public")] == [0]
    with pytest.raises(ValueError, match="access"):
        parking.land("privé")


def test_land_leaves_out_the_underground():
    tags = {"amenity": "parking", "access": "private", "parking": "underground"}
    assert uv.Parking.from_osm(osm((tags, box(0, 0, 9, 9)))).land().empty


def test_from_table():
    survey = gpd.GeoDataFrame(
        {"nb": [3, None], "ref": ["a", "b"]},
        geometry=[Point(5.4, 43.3), Point(5.5, 43.3)],
        crs=4326,
    )
    parking = uv.Parking.from_table(
        survey, "Survey", {"places": "nb", "id": "ref"}, kind="street"
    )
    assert parking.data.crs == 2154
    assert set(parking.data["kind"]) == {"street"}
    assert parking.data["places"].sum() == 3
    with pytest.raises(ValueError, match="unknown columns"):
        uv.Parking.from_table(survey, "Survey", {"places_total": "nb"})
    with pytest.raises(ValueError, match="absent from data"):
        uv.Parking.from_table(survey, "Survey", {"places": "nb_places"})
    with pytest.raises(ValueError, match="unknown values"):
        uv.Parking.from_table(survey, "Survey", kind="garage")


def test_merge(raw):
    parking = uv.Parking.from_osm(raw)
    other = gpd.GeoDataFrame(geometry=[Point(45, 10), Point(900, 0)], crs=2154)
    merged = parking.merge(uv.Parking.from_table(other, "City"), 10)
    assert len(merged) == len(parking) + 1
    assert merged.data["source"].iloc[-1] == "City"
    street = uv.Parking.from_table(other, "City", kind="street")
    assert len(parking.merge(street, 10)) == len(parking) + 2


def test_select(raw):
    parking = uv.Parking.from_osm(raw)
    assert len(parking.select(vehicle="bicycle")) == 1
    assert len(parking.select(kind=["street", "space"])) == 2
    assert len(parking.select(vehicle="car", access="private")) == 2
    with pytest.raises(ValueError, match="unknown column"):
        parking.select(color="red")
    with pytest.raises(ValueError, match="unknown values"):
        parking.select(kind="garage")


def test_parquet(raw, tmp_path):
    parking = uv.Parking.from_osm(raw)
    path = tmp_path / "new" / "parking.parquet"
    parking.to_parquet(path)
    back = uv.Parking.from_parquet(path)
    key = "id"
    pd.testing.assert_frame_equal(
        pd.DataFrame(back.data.sort_values(key, ignore_index=True)),
        pd.DataFrame(parking.data.sort_values(key, ignore_index=True)),
    )
    assert back.data.attrs["provenance"] == parking.data.attrs["provenance"]
    assert len(uv.Parking.from_parquet(path, bbox=(90, 0, 150, 30))) == 1


def test_dunder_methods(raw):
    parking = uv.Parking.from_osm(raw)
    assert len(parking) == 7 and parking == uv.Parking.from_osm(raw)
    assert parking != parking.select(vehicle="car")
    assert repr(parking) == "Parking(7 objects, source: OpenStreetMap)"
    assert parking.summary()["objects"].sum() == 7


def test_wrong_data():
    points = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=2154)
    with pytest.raises(TypeError):
        uv.Parking(pd.DataFrame())
    with pytest.raises(ValueError, match="missing columns"):
        uv.Parking(points)
    with pytest.raises(ValueError, match="negative"):
        uv.Parking.from_table(points.assign(n=-1), "x", {"places": "n"})
