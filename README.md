# urbanvehicles

Vehicles in the city: where they are parked, and how many they are.

- **Parking** (`Parking`): car parks, parking along streets, spaces and bicycle
  parking, from OpenStreetMap or any table, with the same columns.
- **Fleet** (`Fleet`): vehicles by commune, engine, Crit'Air, user and year, from
  the statistics of the SDES.
- **Balance**: demand of the households, supply and matching by street. These
  functions come from a prototype and their API will change.

Planned: road accidents (BAAC) and deliveries.

The library reads files already downloaded. The downloads are made by
[urbandata-fr](https://github.com/chourmo/urbandata-fr), which it does not need.

## Parking places of OpenStreetMap

```python
from urbandata_fr import OpenStreetMap     # in an environment which has it
from urbanvehicles import OSM_TAGS, Parking

[path] = OpenStreetMap().download(
    "osm", zone="provence-alpes-cote-d-azur", latest=True, tags=OSM_TAGS
)
parking = Parking.from_osm(path)
parking.summary()
parking.select(vehicle="car", kind="car_park")
parking.to_parquet("parking.parquet")
```

One row per object. What the source does not say stays missing: in OpenStreetMap,
more than half of the objects have no `access` (59 % in Provence-Alpes-Côte d'Azur,
December 2026).

| Column | Values |
|---|---|
| `vehicle` | `car`, `bicycle`, `motorcycle` |
| `kind` | `car_park`, `street`, `space` (outside a car park), `entrance` (car park without known footprint) |
| `structure` | `surface`, `underground`, `multi_storey`, `rooftop`, `box` |
| `access` | `public`, `customers`, `private` |
| `places` | number of places declared by the source |
| `spaces` | places drawn one by one in the object, often only some of them |

OpenStreetMap data is under the
[ODbL](https://www.openstreetmap.org/copyright): credit "© OpenStreetMap
contributors", and share under the same licence a database derived from it.

## Public space

A public car park belongs to the public space. `parking.land()` gives the
footprints of the car parks reserved to customers or private, to stop the
right-of-way of a street there. `unknown=True` adds those without known access.

## Other sources

```python
city = Parking.from_table(table, "City", {"places": "nb_places", "id": "id"})
parking = city.merge(parking, max_distance=20)   # the most reliable source first
```

## Fleet of vehicles

```python
from urbandata_fr import DiDo
from urbanvehicles import Fleet
from urbanvehicles.fleet import SDES_DATASET

[path] = DiDo().download("fleet", dataset=SDES_DATASET, latest=True, parquet=True)
fleet = Fleet.from_sdes(path, communes=["13"])
fleet.total(groupe="VP", statut="Particulier")   # cars of the households, by commune
fleet.total(["annee", "critair"], groupe="VP")
```

A vehicle is counted in the commune of its registration certificate, which is not
always where it is used. Marseille, Lyon and Paris are in districts.

## Development

```bash
pixi run test
pixi run lint
pixi run format
pixi run -e docs docs             # documentation, in docs/_build/html
```

The tests use synthetic data only: no data goes into this repository.

## License

MIT
