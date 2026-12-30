"""Fleet of road vehicles by commune, from the statistics of the SDES."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .files import make_provenance, read_provenance, write_parquet

SDES_DATASET = "682c33e7d455a8571c7d00ff"
"""Id of the fleet by commune on DiDo, for ``urbandata_fr.DiDo.search``."""

COLUMNS = {
    "commune": (
        "Code INSEE de la commune du certificat d'immatriculation, arrondissement "
        "à Paris, Lyon et Marseille ; 00000 et codes en 000 : commune inconnue"
    ),
    "nom": "Nom de la commune",
    "carburant": "Énergie du véhicule",
    "critair": "Vignette Crit'Air",
    "statut": "Statut de l'utilisateur : Particulier ou Professionnel",
    "groupe": (
        "VP voiture particulière, VUL utilitaire léger, PL poids lourd, "
        "TCP transport en commun de personnes"
    ),
    "categorie": "Catégorie de véhicule du SDES",
    "annee": "Année, au 1er janvier",
    "vehicules": "Nombre de véhicules, les lignes à zéro sont absentes",
}
"""Documentation of the columns, written in the Parquet files."""

_SOURCE = {
    "COMMUNE_CODE": "commune",
    "COMMUNE_NOM": "nom",
    "CARBURANT": "carburant",
    "CRIT_AIR": "critair",
    "STATUT_UTILISATEUR": "statut",
    "GROUPE": "groupe",
    "CATEGORIE": "categorie",
}
_KEYS = [c for c in COLUMNS if c != "vehicules"]


class Fleet:
    """Vehicles by commune, engine, Crit'Air, user, type and year.

    Parameters
    ----------
    data : pandas.DataFrame
        Table with the columns ``COLUMNS``, one row per combination.

    Attributes
    ----------
    data : pandas.DataFrame
        The table, with pyarrow types.
    """

    def __init__(self, data: pd.DataFrame):
        missing = set(COLUMNS) - set(data.columns)
        if missing:
            raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        self.data = data[list(COLUMNS)]

    @classmethod
    def from_sdes(
        cls,
        path: str | os.PathLike,
        *,
        communes: Iterable[str] | None = None,
        years: Iterable[int] | None = None,
        edition: str | None = None,
    ) -> Fleet:
        """Read the Parquet file of the SDES written by ``urbandata_fr.DiDo``.

        The source has one column per year; here one row per year, without the zeros.

        Parameters
        ----------
        path : path
            The file, with the original columns of the SDES.
        communes : iterable of str, optional
            INSEE codes to keep, or their beginning: ``["13", "83"]``. Marseille is
            in its districts, 13201 to 13216.
        years : iterable of int, optional
            Years to keep, all by default.
        edition : str, optional
            Edition of the file, for the provenance.
        """
        names = pq.read_schema(path).names
        found = {int(m[1]): n for n in names if (m := re.fullmatch(r"PARC_(\d{4})", n))}
        missing = set(_SOURCE) - set(names)
        if missing or not found:
            raise ValueError(
                f"not the fleet of the SDES, missing: {sorted(missing) or 'PARC_...'}"
            )
        wanted = sorted(found) if years is None else sorted({int(y) for y in years})
        if absent := set(wanted) - set(found):
            raise ValueError(f"years absent from the file: {sorted(absent)}")
        table = pq.read_table(path, columns=[*_SOURCE, *(found[y] for y in wanted)])
        if communes is not None:
            if isinstance(communes, str):
                raise TypeError("communes must be a list of codes")
            codes = [re.escape(str(c)) for c in communes]
            code = table["COMMUNE_CODE"]
            table = table.filter(
                pc.match_substring_regex(code, f"^({'|'.join(codes)})")
                if codes
                else pa.array(np.zeros(len(table), dtype=bool))
            )
        parts = []
        for year in wanted:
            values = table[found[year]].cast(pa.int32())
            part = table.select(list(_SOURCE)).rename_columns(list(_SOURCE.values()))
            part = part.append_column(
                "annee", pa.repeat(pa.scalar(year, pa.int16()), len(part))
            )
            part = part.append_column("vehicules", values)
            parts.append(part.filter(pc.greater(values, 0)))
        if not parts:
            raise ValueError("no year asked")
        long = pa.concat_tables(parts)
        # spelling of the source
        statut = pc.if_else(
            pc.equal(long["statut"], "Professionel"), "Professionnel", long["statut"]
        )
        long = long.set_column(long.schema.get_field_index("statut"), "statut", statut)
        long = long.sort_by([(k, "ascending") for k in _KEYS])
        data = long.replace_schema_metadata(None).to_pandas(types_mapper=pd.ArrowDtype)
        data.attrs["provenance"] = make_provenance(
            path,
            {
                "communes": None if communes is None else sorted(map(str, communes)),
                "years": wanted,
            },
            edition,
        )
        return cls(data)

    @classmethod
    def from_parquet(cls, path: str | os.PathLike) -> Fleet:
        """Read a file of `to_parquet`."""
        data = pq.read_table(path).replace_schema_metadata(None)
        data = data.to_pandas(types_mapper=pd.ArrowDtype)
        if (provenance := read_provenance(path)) is not None:
            data.attrs["provenance"] = provenance
        return cls(data)

    def to_parquet(self, path: str | os.PathLike) -> None:
        """Write a Parquet file, with its provenance and documented columns."""
        write_parquet(self.data, path, COLUMNS)

    @property
    def years(self) -> list[int]:
        """Years of the table."""
        return sorted(int(y) for y in self.data["annee"].unique())

    def total(
        self,
        by: str | list[str] = "commune",
        *,
        year: int | None = None,
        groupe: str | None = None,
        statut: str | None = None,
    ) -> pd.Series:
        """Number of vehicles by one or several columns.

        ``total(groupe="VP", statut="Particulier")`` gives the cars of the households
        by commune, without the cars of companies and rental companies: the input of
        `split_two_plus`.

        Parameters
        ----------
        by : str or list of str
            Columns of the result.
        year : int, optional
            The latest year by default, except when ``by`` contains annee.
        groupe, statut : str, optional
            Only these vehicles.
        """
        by = [by] if isinstance(by, str) else list(by)
        if odd := set(by) - set(_KEYS):
            raise ValueError(f"unknown columns: {', '.join(sorted(odd))}")
        data = self.data
        if year is None and "annee" not in by and len(data):
            year = self.years[-1]
        for name, value in {"annee": year, "groupe": groupe, "statut": statut}.items():
            if value is None:
                continue
            if value not in set(data[name].unique()):
                raise ValueError(f"no vehicle with {name} = {value!r}")
            data = data[data[name] == value]
        return (
            data.astype({"vehicules": "int64[pyarrow]"}).groupby(by)["vehicules"].sum()
        )

    def __len__(self) -> int:
        return len(self.data)

    def __bool__(self) -> bool:
        return True

    def __eq__(self, other) -> bool:
        if not isinstance(other, Fleet):
            return NotImplemented
        return self.data.equals(other.data)

    __hash__ = None

    def __repr__(self) -> str:
        if not len(self):
            return "Fleet(empty)"
        years = self.years
        return (
            f"Fleet({self.data['commune'].nunique()} communes, "
            f"{years[0]}-{years[-1]}, {len(self)} rows)"
        )
