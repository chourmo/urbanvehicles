"""Parking places of a territory, from OpenStreetMap or any table."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Mapping

import geopandas as gpd
import numpy as np
import pandas as pd

from .files import make_provenance, read_provenance, write_parquet
from .supply import conflate

logger = logging.getLogger(__name__)

OSM_TAGS = {
    "amenity": [
        "parking",
        "parking_space",
        "parking_entrance",
        "bicycle_parking",
        "motorcycle_parking",
    ]
}
"""Tags of the parking objects of OpenStreetMap, for ``urbandata_fr.read_osm``."""

COLUMNS = {
    "id": "Identifiant dans la source, way/123 pour OpenStreetMap",
    "source": "Nom de la source",
    "vehicle": "Véhicule accueilli : car, bicycle ou motorcycle",
    "kind": (
        "Type : car_park (parking), street (sur rue), space (place isolée), "
        "entrance (entrée d'un parking dont l'emprise n'est pas connue)"
    ),
    "structure": (
        "Construction : surface, underground, multi_storey, rooftop, box ; NA inconnue"
    ),
    "access": (
        "Accès : public, customers (clients), private (réservé ou interdit), NA inconnu"
    ),
    "paid": "Vrai si payant, faux si gratuit, NA inconnu",
    "park_ride": "Vrai pour un parc relais, NA inconnu",
    "places": "Nombre de places déclaré par la source, NA inconnu",
    "places_disabled": "Dont places réservées aux personnes handicapées, NA inconnu",
    "places_charging": "Dont places avec recharge électrique, NA inconnu",
    "spaces": (
        "Nombre de places dessinées une à une dans l'objet, souvent une partie "
        "seulement des places"
    ),
    "name": "Nom",
}
"""Documentation of the columns, written in the Parquet files."""

VEHICLES = ("car", "bicycle", "motorcycle")
KINDS = ("car_park", "street", "space", "entrance")
STRUCTURES = ("surface", "underground", "multi_storey", "rooftop", "box")
ACCESS = ("public", "customers", "private")

_STRINGS = ("id", "source", "vehicle", "kind", "structure", "access", "name")
_BOOLEANS = ("paid", "park_ride")
_INTEGERS = ("places", "places_disabled", "places_charging", "spaces")
_ALLOWED = {
    "vehicle": VEHICLES,
    "kind": KINDS,
    "structure": STRUCTURES,
    "access": ACCESS,
}

# Values of OpenStreetMap. The values absent from these tables are unknown.
_OSM_ACCESS = {
    "yes": "public",
    "public": "public",
    "permissive": "public",
    "designated": "public",
    "destination": "public",
    "customers": "customers",
    "private": "private",
    "no": "private",
    "permit": "private",
    "residents": "private",
    "employees": "private",
    "delivery": "private",
    "emergency": "private",
}
_OSM_STREET = ("street_side", "lane", "layby", "shoulder", "on_kerb", "half_on_kerb")
_OSM_STRUCTURE = {
    "surface": "surface",
    "underground": "underground",
    "multi-storey": "multi_storey",
    "rooftop": "rooftop",
    "carports": "box",
    "garage_boxes": "box",
    "sheds": "box",
} | dict.fromkeys(_OSM_STREET, "surface")
_OSM_VEHICLE = {"bicycle_parking": "bicycle", "motorcycle_parking": "motorcycle"}
_OSM_KEYS = (
    "amenity",
    "access",
    "fee",
    "parking",
    "park_ride",
    "capacity",
    "capacity:disabled",
    "capacity:charging",
    "name",
)


class Parking:
    """Parking places of a territory, one row per object.

    The same columns whatever the source (see ``COLUMNS``): an object may be a car
    park, parking along a street, a single space or the entrance of a car park
    without known footprint, for cars, bicycles or motorcycles. An unknown value is
    missing, never guessed.

    A public car park belongs to the public space: `land` gives only the car parks
    reserved to some users, to cut a street right-of-way for instance.

    Parameters
    ----------
    data : geopandas.GeoDataFrame
        Table with a CRS and at least the columns source, vehicle and kind; the
        missing columns are added, empty. Other columns are kept.

    Attributes
    ----------
    data : geopandas.GeoDataFrame
        The table, with pyarrow types.

    See Also
    --------
    from_osm, from_table, from_parquet
    """

    def __init__(self, data: gpd.GeoDataFrame):
        if not isinstance(data, gpd.GeoDataFrame):
            raise TypeError("data must be a GeoDataFrame")
        if data.crs is None:
            raise ValueError("data must have a CRS")
        missing = {"source", "vehicle", "kind"} - set(data.columns)
        if missing:
            raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        geometry = data.geometry
        columns = {}
        for name in COLUMNS:
            values = data.get(name)
            if values is None:
                values = pd.Series(pd.NA, index=data.index, dtype="object")
            if name in _STRINGS:
                values = values.astype("string[pyarrow]")
            elif name in _BOOLEANS:
                values = values.astype("boolean").astype("bool[pyarrow]")
            else:
                values = values.astype("Int32").astype("int32[pyarrow]")
                if (values < 0).any():
                    raise ValueError(f"{name} has negative values")
            columns[name] = values
        for name, allowed in _ALLOWED.items():
            odd = set(columns[name].dropna().unique()) - set(allowed)
            if odd:
                raise ValueError(f"{name}: unknown values {sorted(odd)}")
        for name in ("source", "vehicle", "kind"):
            if columns[name].isna().any():
                raise ValueError(f"{name} has missing values")
        others = [c for c in data if c not in COLUMNS and c != geometry.name]
        frame = pd.DataFrame(columns | {c: data[c] for c in others}, index=data.index)
        self.data = gpd.GeoDataFrame(
            frame, geometry=gpd.GeoSeries(geometry, crs=data.crs)
        ).reset_index(drop=True)
        self.data.attrs = dict(data.attrs)

    # ------------------------------------------------------------- sources
    @classmethod
    def from_osm(
        cls,
        source: gpd.GeoDataFrame | str | os.PathLike,
        crs="EPSG:2154",
        *,
        edition: str | None = None,
    ) -> Parking:
        """Parking objects of OpenStreetMap.

        The spaces drawn inside a car park are counted in its column spaces, and
        removed: they would be counted twice. They are not used as its number of
        places, because often only some of them are drawn. The entrances within 5 m
        of a car park are removed too.

        ``access`` is missing for more than half of the objects: it stays missing.

        Parameters
        ----------
        source : geopandas.GeoDataFrame or path
            Result of ``urbandata_fr.read_osm`` or file of ``convert_osm``, with the
            tags ``OSM_TAGS``: columns osm_type, osm_id, tags (JSON) and geometry.
        crs : optional
            Projected CRS of the result, Lambert 93 by default.
        edition : str, optional
            Date of the data, for the provenance.
        """
        path = None if isinstance(source, gpd.GeoDataFrame) else source
        raw = source if path is None else gpd.read_parquet(path)
        missing = {"osm_type", "osm_id", "tags"} - set(raw.columns)
        if missing:
            raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        raw = raw.to_crs(crs).reset_index(drop=True)
        if not raw.crs.is_projected:
            raise ValueError("crs must be projected")
        parsed = [json.loads(t) for t in raw["tags"]]
        tags = pd.DataFrame(
            {k: [t.get(k) for t in parsed] for k in _OSM_KEYS},
            index=raw.index,
            dtype="string[pyarrow]",
        )
        amenity = tags["amenity"]
        known = amenity.isin(OSM_TAGS["amenity"])

        kind = pd.Series("car_park", index=raw.index, dtype="string[pyarrow]")
        kind[tags["parking"].isin(_OSM_STREET)] = "street"
        kind[amenity == "parking_space"] = "space"
        kind[amenity == "parking_entrance"] = "entrance"
        vehicle = amenity.map(_OSM_VEHICLE).fillna("car")
        structure = tags["parking"].map(_OSM_STRUCTURE)
        places = _count(tags["capacity"])
        # a space is one place unless it says otherwise; an entrance has none
        places = places.mask((kind == "space") & places.isna(), 1)
        places = places.mask(kind == "entrance")
        data = gpd.GeoDataFrame(
            {
                "id": raw["osm_type"].astype("string[pyarrow]")
                + "/"
                + raw["osm_id"].astype("string[pyarrow]"),
                "source": "OpenStreetMap",
                "vehicle": vehicle,
                "kind": kind,
                "structure": structure,
                "access": tags["access"].map(_OSM_ACCESS),
                "paid": _yes_no(tags["fee"]),
                "park_ride": _yes_no(tags["park_ride"], others=True),
                "places": places,
                "places_disabled": _count(tags["capacity:disabled"]),
                "places_charging": _count(tags["capacity:charging"]),
                "name": tags["name"],
            },
            geometry=raw.geometry,
            crs=raw.crs,
        )[known & raw.geometry.notna()].reset_index(drop=True)
        data = _nest(data)
        data.attrs["provenance"] = make_provenance(
            path, {"source": "OpenStreetMap", "crs": str(crs)}, edition
        )
        return cls(data)

    @classmethod
    def from_table(
        cls,
        data: gpd.GeoDataFrame,
        source: str,
        columns: Mapping[str, str] | None = None,
        *,
        crs="EPSG:2154",
        **values,
    ) -> Parking:
        """Parking objects of any table: survey, operator, local open data.

        Parameters
        ----------
        data : geopandas.GeoDataFrame
            The objects, with a CRS.
        source : str
            Name of the source.
        columns : mapping, optional
            Column of the table for a column of ``COLUMNS``:
            ``{"places": "nb_places", "id": "id"}``.
        crs : optional
            CRS of the result, Lambert 93 by default.
        **values
            Value of a column for all the objects: ``kind="street"``. The vehicle is
            a car and the kind a car park by default.
        """
        columns = dict(columns or {})
        unknown = (set(columns) | set(values)) - (set(COLUMNS) - {"source"})
        if unknown:
            raise ValueError(f"unknown columns: {', '.join(sorted(unknown))}")
        twice = set(columns) & set(values)
        if twice:
            raise ValueError(f"given twice: {', '.join(sorted(twice))}")
        absent = set(columns.values()) - set(data.columns)
        if absent:
            raise ValueError(f"columns absent from data: {', '.join(sorted(absent))}")
        if data.crs is None:
            raise ValueError("data must have a CRS")
        constants = {"vehicle": "car", "kind": "car_park"} | values
        frame = {k: data[v] for k, v in columns.items()}
        frame |= {k: v for k, v in constants.items() if k not in columns}
        table = gpd.GeoDataFrame(
            pd.DataFrame(frame | {"source": source}, index=data.index),
            geometry=data.geometry,
            crs=data.crs,
        ).to_crs(crs)
        table.attrs["provenance"] = make_provenance(
            None, {"source": source, "columns": columns, "values": values}
        )
        return cls(table)

    @classmethod
    def from_parquet(cls, path: str | os.PathLike, bbox=None) -> Parking:
        """Read a file of `to_parquet`, or only its objects in a bbox."""
        data = gpd.read_parquet(path, bbox=bbox)
        if (provenance := read_provenance(path)) is not None:
            data.attrs["provenance"] = provenance
        return cls(data.drop(columns="bbox", errors="ignore"))

    def to_parquet(self, path: str | os.PathLike) -> None:
        """Write a GeoParquet file, with its provenance and documented columns."""
        write_parquet(self.data, path, COLUMNS)

    # --------------------------------------------------------------- views
    def select(self, **criteria) -> Parking:
        """Objects whose columns have the given value, or one of the given values.

        ``select(vehicle="car", access=["private", "customers"])``. A missing value
        is never selected.
        """
        keep = np.ones(len(self.data), dtype=bool)
        for name, wanted in criteria.items():
            if name not in self.data.columns or name == self.data.geometry.name:
                raise ValueError(f"unknown column {name!r}")
            if isinstance(wanted, str) or not isinstance(wanted, Iterable):
                wanted = [wanted]
            wanted = list(wanted)
            if odd := set(wanted) - set(_ALLOWED.get(name, wanted)):
                raise ValueError(f"{name}: unknown values {sorted(odd)}")
            keep &= self.data[name].isin(wanted).to_numpy(dtype=bool)
        return Parking(self.data[keep])

    def land(
        self,
        access: Iterable[str] = ("private", "customers"),
        *,
        unknown: bool = False,
    ) -> gpd.GeoSeries:
        """Footprints of the car parks on the ground which some users only may use.

        They are not in the public space: ``urbanstreets.Ground(private=...)`` stops
        the right-of-way there. Parking along streets, underground and on roofs is
        left out, and so are the public car parks.

        Parameters
        ----------
        access : iterable of str
            Values of access to keep.
        unknown : bool
            Also the car parks whose access is unknown.
        """
        access = [access] if isinstance(access, str) else list(access)
        if odd := set(access) - set(ACCESS):
            raise ValueError(f"access: unknown values {sorted(odd)}")
        d = self.data
        keep = d["access"].isin(access)
        if unknown:
            keep |= d["access"].isna()
        keep &= d["kind"].isin(["car_park", "space"])
        keep &= ~d["structure"].fillna("").isin(["underground", "rooftop"])
        keep &= d.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
        return d.geometry[keep.to_numpy(dtype=bool)].reset_index(drop=True)

    def merge(self, other: Parking, max_distance: float) -> Parking:
        """Add the objects of a less reliable source which are not already here.

        An object of ``other`` is dropped when an object of the same vehicle and kind
        is within ``max_distance`` (units of the CRS).
        """
        if not isinstance(other, Parking):
            raise TypeError("other must be a Parking")
        if other.data.crs != self.data.crs:
            raise ValueError("both must have the same CRS")
        merged = conflate(
            self.data,
            other.data,
            max_distance=max_distance,
            by=["vehicle", "kind"],
        )
        blocks = [p.data.attrs.get("provenance") for p in (self, other)]
        merged.attrs["provenance"] = make_provenance(
            None, {"merged": blocks, "max_distance": max_distance}
        )
        return Parking(merged)

    def summary(self) -> pd.DataFrame:
        """Objects and declared places by vehicle, kind and access."""
        groups = self.data.groupby(["vehicle", "kind", "access"], dropna=False)
        return groups.agg(
            objects=("source", "size"),
            with_places=("places", "count"),
            places=("places", "sum"),
        ).reset_index()

    def __len__(self) -> int:
        return len(self.data)

    def __bool__(self) -> bool:
        return True

    def __eq__(self, other) -> bool:
        if not isinstance(other, Parking):
            return NotImplemented
        return self.data.crs == other.data.crs and self.data.equals(other.data)

    __hash__ = None

    def __repr__(self) -> str:
        sources = ", ".join(sorted(self.data["source"].unique()))
        return f"Parking({len(self)} objects, source: {sources or 'none'})"


def _count(values: pd.Series) -> pd.Series:
    """Whole numbers of a text column, "no" is zero, the rest is missing."""
    values = values.str.strip().replace("no", "0")
    # a missing condition would count as true
    whole = values.str.fullmatch(r"\d{1,6}").fillna(False).astype(bool)
    return values.where(whole).astype("Int32")


def _yes_no(values: pd.Series, *, others: bool | None = None) -> pd.Series:
    """True for "yes", False for "no"; other values are ``others`` (None: missing)."""
    found = pd.Series(pd.NA, index=values.index, dtype="boolean")
    if others is not None:
        found[values.notna().to_numpy(dtype=bool)] = others
    found[values.eq("yes").fillna(False).to_numpy(dtype=bool)] = True
    found[values.isin(["no"]).to_numpy(dtype=bool)] = False
    return found


def _nest(data: gpd.GeoDataFrame, reach: float = 5.0) -> gpd.GeoDataFrame:
    """Count the spaces in their car park, and drop them and the known entrances."""
    # by position: data has a default index
    area = data.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    cars = data["vehicle"] == "car"
    parks = data[(data["kind"].isin(["car_park", "street"]) & cars & area)]
    spaces = data[data["kind"] == "space"]
    entrances = data[data["kind"] == "entrance"]

    points = spaces.geometry.representative_point()
    space, park = parks.sindex.query(points, predicate="within")
    # a space in several car parks belongs to the smallest one
    pairs = pd.DataFrame({"space": space, "park": park})
    pairs["area"] = parks.area.to_numpy()[park]
    pairs = pairs.sort_values(["space", "area", "park"]).drop_duplicates("space")
    inside = spaces.index[pairs["space"]]
    drawn = data.loc[inside, "places"].groupby(parks.index[pairs["park"]]).sum()
    data["spaces"] = drawn.reindex(data.index).astype("Int32")

    near = parks.sindex.query(entrances.geometry, predicate="dwithin", distance=reach)
    known = entrances.index[np.unique(near[0])]
    logger.info(
        "%d spaces in a car park and %d entrances of a car park removed",
        len(inside),
        len(known),
    )
    return data.drop(index=inside.union(known)).reset_index(drop=True)
