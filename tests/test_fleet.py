"""Fleet of vehicles from a small file shaped as the one of the SDES."""

import pandas as pd
import pytest

import urbanvehicles as uv


@pytest.fixture
def path(tmp_path):
    rows = [
        ("01001", "A", "Diesel", "Crit'Air 2", "Particulier", "VP", "VP", 5, 4),
        ("01001", "A", "Diesel", "Crit'Air 2", "Professionel", "VP", "VP", 1, 2),
        ("13201", "M", "Essence", "Crit'Air 1", "Particulier", "VP", "VP", 0, 7),
        ("13201", "M", "Diesel", "Crit'Air 2", "Professionel", "VUL", "CAMTTE", 3, 0),
    ]
    columns = ["COMMUNE_CODE", "COMMUNE_NOM", "CARBURANT", "CRIT_AIR"]
    columns += ["STATUT_UTILISATEUR", "GROUPE", "CATEGORIE", "PARC_2025", "PARC_2026"]
    path = tmp_path / "parc_2026-06.parquet"
    pd.DataFrame(rows, columns=columns).to_parquet(path, index=False)
    return path


def test_from_sdes(path):
    fleet = uv.Fleet.from_sdes(path, edition="2026-06")
    assert len(fleet) == 6 and fleet.years == [2025, 2026]
    assert set(fleet.data["statut"]) == {"Particulier", "Professionnel"}
    assert fleet.data["vehicules"].sum() == 22
    source = fleet.data.attrs["provenance"]["sources"][0]
    assert source["edition"] == "2026-06"


def test_filters(path):
    assert set(uv.Fleet.from_sdes(path, communes=["13"]).data["commune"]) == {"13201"}
    assert uv.Fleet.from_sdes(path, years=[2025]).data["vehicules"].sum() == 9
    assert len(uv.Fleet.from_sdes(path, communes=[])) == 0
    with pytest.raises(ValueError, match="years absent"):
        uv.Fleet.from_sdes(path, years=[1999])
    with pytest.raises(TypeError):
        uv.Fleet.from_sdes(path, communes="13")


def test_total(path):
    fleet = uv.Fleet.from_sdes(path)
    assert fleet.total(groupe="VP", statut="Particulier").to_dict() == {
        "01001": 4,
        "13201": 7,
    }
    assert fleet.total("annee").to_dict() == {2025: 9, 2026: 13}
    assert fleet.total(year=2025)["13201"] == 3
    with pytest.raises(ValueError, match="no vehicle"):
        fleet.total(groupe="AVION")
    with pytest.raises(ValueError, match="unknown columns"):
        fleet.total("couleur")


def test_parquet_and_dunder(path, tmp_path):
    fleet = uv.Fleet.from_sdes(path)
    fleet.to_parquet(tmp_path / "out" / "fleet.parquet")
    back = uv.Fleet.from_parquet(tmp_path / "out" / "fleet.parquet")
    assert back == fleet
    assert back.data.attrs["provenance"] == fleet.data.attrs["provenance"]
    assert repr(fleet) == "Fleet(2 communes, 2025-2026, 6 rows)"


def test_not_the_fleet(tmp_path):
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "x.parquet")
    with pytest.raises(ValueError, match="not the fleet"):
        uv.Fleet.from_sdes(tmp_path / "x.parquet")
