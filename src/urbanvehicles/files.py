"""Parquet files with their provenance and the documentation of their columns."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import geopandas as gpd
import pandas as pd
import provenancehelpers as ph
import pyarrow as pa
import pyarrow.parquet as pq

ROW_GROUP_SIZE = 100_000


def write_parquet(
    data: pd.DataFrame, path: str | os.PathLike, columns: Mapping
) -> None:
    """Write a table, or a GeoParquet file sorted by place, without its index.

    The ``provenance`` of the attrs goes in the metadata of the file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    provenance = data.attrs.get("provenance")
    data = data.copy(deep=False)
    data.attrs = {}
    if isinstance(data, gpd.GeoDataFrame):
        if len(data) > 1:
            order = data.geometry.hilbert_distance().argsort(kind="stable")
            data = data.iloc[order]
        buffer = pa.BufferOutputStream()
        data.to_parquet(buffer, index=False, write_covering_bbox=True)
        table = pq.read_table(pa.BufferReader(buffer.getvalue()))
    else:
        table = pa.Table.from_pandas(data, preserve_index=False)
    if provenance is not None:
        table = ph.attach(table, provenance)
    described = {name: {"description": text} for name, text in columns.items()}
    table = ph.attach_columns(table, described)
    pq.write_table(table, path, compression="zstd", row_group_size=ROW_GROUP_SIZE)


def read_provenance(path: str | os.PathLike) -> dict | None:
    """Provenance block of a Parquet file, None if it has none."""
    return ph.from_metadata(pq.read_schema(path).metadata)


def make_provenance(
    source: str | os.PathLike | None, parameters: Mapping, edition: str | None = None
) -> dict:
    """Provenance of a table made from a file, or from a table in memory."""
    sources = [] if source is None else [ph.source(Path(source), edition=edition)]
    return ph.make_provenance(
        "urbanvehicles", software=["pandas"], sources=sources, parameters=parameters
    )
