import unittest

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Point

from urbanvehicles.matching import (
    match_supply_demand,
    match_supply_demand_probabilistic,
)


def frame(counts, geometries, crs="EPSG:2154", index=None):
    return gpd.GeoDataFrame(
        {"spaces": counts}, geometry=geometries, crs=crs, index=index
    )


def remaining(frame, matches, index_col):
    allocated = np.zeros(len(frame), dtype=np.int64)
    positions = frame.index.get_indexer(matches[index_col])
    assert (positions >= 0).all()
    np.add.at(allocated, positions, matches["count"].to_numpy())
    return frame["spaces"].to_numpy() - allocated


class MatchParkingTests(unittest.TestCase):
    def test_capacity_competition_and_later_candidate(self):
        demand = frame([3, 2, 4], [Point(0, 0), Point(1, 0), Point(20, 0)])
        supply = frame([2, 4], [Point(0, 0), Point(3, 0)])
        matches, unmet, unused = match_supply_demand(
            demand, supply, demand_col="spaces", capacity_col="spaces", max_distance=4
        )
        self.assertEqual(
            matches.to_dict("records"),
            [
                {"demand_pos": 0, "supply_pos": 0, "distance": 0.0, "count": 2},
                {"demand_pos": 1, "supply_pos": 1, "distance": 2.0, "count": 2},
                {"demand_pos": 0, "supply_pos": 1, "distance": 3.0, "count": 1},
            ],
        )
        np.testing.assert_array_equal(unmet, [0, 0, 4])
        np.testing.assert_array_equal(unused, [0, 1])

    def test_geometry_distance_threshold_and_duplicate_indices(self):
        demand = frame([1, 1], [Point(1, 1), Point(20, 0)], index=[8, 8])
        supply = frame([1, 1], [LineString([(0, 0), (10, 0)]), Point(22, 0)])
        matches, unmet, unused = match_supply_demand(
            demand, supply, demand_col="spaces", capacity_col="spaces", max_distance=1
        )
        self.assertEqual(
            matches.to_dict("records"),
            [{"demand_pos": 0, "supply_pos": 0, "distance": 1.0, "count": 1}],
        )
        np.testing.assert_array_equal(unmet, [0, 1])
        np.testing.assert_array_equal(unused, [0, 1])

    def test_candidate_limit_and_batch_independence(self):
        demand = frame([1, 1], [Point(0, 0), Point(0, 0)])
        supply = frame([1, 1], [Point(0, 0), Point(1, 0)])
        kwargs = {"demand_col": "spaces", "capacity_col": "spaces", "max_distance": 2}
        limited, unmet, unused = match_supply_demand(
            demand, supply, max_candidates=1, batch_size=1, **kwargs
        )
        self.assertEqual(limited["count"].sum(), 1)
        np.testing.assert_array_equal(unmet, [0, 1])
        np.testing.assert_array_equal(unused, [0, 1])
        first = match_supply_demand(
            demand, supply, max_candidates=2, batch_size=1, **kwargs
        )
        second = match_supply_demand(
            demand, supply, max_candidates=2, batch_size=10, **kwargs
        )
        self.assertEqual(first[0].to_dict("records"), second[0].to_dict("records"))
        np.testing.assert_array_equal(first[1], [0, 0])
        np.testing.assert_array_equal(first[2], [0, 0])

    def test_zero_and_empty(self):
        demand = frame([0, 2], [Point(0, 0), Point(0, 0)])
        supply = frame([0, 3], [Point(0, 0), Point(0, 0)])
        kwargs = {"demand_col": "spaces", "capacity_col": "spaces", "max_distance": 0}
        matches, unmet, unused = match_supply_demand(demand, supply, **kwargs)
        self.assertEqual(matches["count"].tolist(), [2])
        np.testing.assert_array_equal(unmet, [0, 0])
        np.testing.assert_array_equal(unused, [0, 1])
        matches, unmet, unused = match_supply_demand(demand, supply.iloc[:0], **kwargs)
        self.assertTrue(matches.empty)
        self.assertEqual(matches["count"].dtype, np.dtype("int64"))
        np.testing.assert_array_equal(unmet, [0, 2])
        self.assertEqual(len(unused), 0)
        matches, unmet, unused = match_supply_demand(demand.iloc[:0], supply, **kwargs)
        self.assertTrue(matches.empty)
        self.assertEqual(len(unmet), 0)
        np.testing.assert_array_equal(unused, [0, 3])

    def test_invalid_inputs(self):
        good = frame([1], [Point(0, 0)])
        kwargs = {"demand_col": "spaces", "capacity_col": "spaces", "max_distance": 2}
        for count in [-1, 1.5, np.nan, np.inf, True, "2", 2**63]:
            with self.subTest(count=count), self.assertRaises(ValueError):
                match_supply_demand(frame([count], [Point(0, 0)]), good, **kwargs)
        for geometry in [None, Point(), Point(float("inf"), 0)]:
            with self.subTest(geometry=geometry), self.assertRaises(ValueError):
                match_supply_demand(frame([1], [geometry]), good, **kwargs)
        with self.assertRaises(ValueError):
            match_supply_demand(good.to_crs(4326), good.to_crs(4326), **kwargs)
        with self.assertRaises(ValueError):
            match_supply_demand(good, good.to_crs(4326), **kwargs)
        for overrides in [
            {"max_distance": -1},
            {"max_distance": np.inf},
            {"max_candidates": 0},
            {"batch_size": 0},
        ]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                match_supply_demand(good, good, **(kwargs | overrides))
        with self.assertRaises(ValueError):
            match_supply_demand(
                frame([2**62, 2**62], [Point(0, 0), Point(0, 0)]),
                good,
                **kwargs,
            )

    def test_random_conservation_and_distance(self):
        rng = np.random.default_rng(42)
        demand = frame(
            rng.integers(0, 6, 200), gpd.points_from_xy(*rng.random((2, 200)))
        )
        supply = frame(
            rng.integers(0, 6, 150), gpd.points_from_xy(*rng.random((2, 150)))
        )
        matches, unmet, unused = match_supply_demand(
            demand,
            supply,
            demand_col="spaces",
            capacity_col="spaces",
            max_distance=0.15,
            max_candidates=8,
            batch_size=17,
        )
        by_demand = np.zeros(len(demand), dtype=np.int64)
        by_supply = np.zeros(len(supply), dtype=np.int64)
        np.add.at(by_demand, matches["demand_pos"], matches["count"])
        np.add.at(by_supply, matches["supply_pos"], matches["count"])
        np.testing.assert_array_equal(by_demand + unmet, demand["spaces"])
        np.testing.assert_array_equal(by_supply + unused, supply["spaces"])
        self.assertTrue((unmet >= 0).all())
        self.assertTrue((unused >= 0).all())
        self.assertTrue((matches["count"] > 0).all())
        self.assertTrue((matches["distance"] <= 0.15).all())


class ProbabilisticMatchTests(unittest.TestCase):
    def test_distance_and_capacity_weighted_sampling(self):
        demand = frame([200_000], [Point(0, 0)])
        supply = frame([1_000_000, 3_000_000], [Point(0, 0), Point(10, 0)])
        matches = match_supply_demand_probabilistic(
            demand,
            supply,
            demand_col="spaces",
            capacity_col="spaces",
            max_distance=10,
            distance_scale=10 / np.log(2),
            seed=42,
        )
        by_supply = matches.set_index("supply_index")["count"]
        self.assertAlmostEqual(by_supply[0] / 200_000, 0.4, delta=0.01)
        self.assertAlmostEqual(by_supply[1] / 200_000, 0.6, delta=0.01)
        np.testing.assert_array_equal(remaining(demand, matches, "demand_index"), [0])
        np.testing.assert_array_equal(
            remaining(supply, matches, "supply_index") + by_supply.sort_index(),
            supply["spaces"],
        )

    def test_proportional_competition_and_resampling(self):
        demand = frame([100, 300], [Point(0, 0), Point(0, 0)])
        supply = frame([200], [Point(0, 0)])
        kwargs = {
            "demand_col": "spaces",
            "capacity_col": "spaces",
            "max_distance": 0,
            "distance_scale": 1,
            "seed": 3,
        }
        matches = match_supply_demand_probabilistic(demand, supply, **kwargs)
        self.assertEqual(matches["count"].tolist(), [50, 150])
        np.testing.assert_array_equal(
            remaining(demand, matches, "demand_index"), [50, 150]
        )
        np.testing.assert_array_equal(remaining(supply, matches, "supply_index"), [0])

        # A highly preferred but too-small supply must not strand demand.
        supply = frame([1, 399], [Point(0, 0), Point(1, 0)])
        matches = match_supply_demand_probabilistic(
            demand, supply, **(kwargs | {"max_distance": 1, "distance_scale": 0.001})
        )
        self.assertEqual(matches["count"].sum(), 400)
        self.assertFalse(matches.duplicated(["demand_index", "supply_index"]).any())
        np.testing.assert_array_equal(
            remaining(demand, matches, "demand_index"), [0, 0]
        )
        np.testing.assert_array_equal(
            remaining(supply, matches, "supply_index"), [0, 0]
        )

    def test_randomized_rounding_and_seed(self):
        positions = np.arange(1000) * 10
        demand = frame(
            np.ones(2000, dtype=np.int64),
            gpd.points_from_xy(np.repeat(positions, 2), np.zeros(2000)),
        )
        supply = frame(
            np.ones(1000, dtype=np.int64),
            gpd.points_from_xy(positions, np.zeros(1000)),
        )
        kwargs = {
            "demand_col": "spaces",
            "capacity_col": "spaces",
            "max_distance": 0,
            "distance_scale": 1,
            "seed": 42,
        }
        matches = match_supply_demand_probabilistic(
            demand, supply, batch_size=17, **kwargs
        )
        repeated = match_supply_demand_probabilistic(
            demand, supply, batch_size=500, **kwargs
        )
        self.assertEqual(matches.to_dict("records"), repeated.to_dict("records"))
        self.assertTrue(420 < (matches["demand_index"] % 2 == 0).sum() < 580)
        self.assertEqual(remaining(demand, matches, "demand_index").sum(), 1000)
        self.assertEqual(remaining(supply, matches, "supply_index").sum(), 0)

    def test_large_counts_and_invalid_parameters(self):
        demand = frame([2**62, 2**62 - 1], [Point(0, 0), Point(0, 0)])
        supply = frame([2**62], [Point(0, 0)])
        kwargs = {
            "demand_col": "spaces",
            "capacity_col": "spaces",
            "max_distance": 0,
            "distance_scale": 1,
            "seed": 42,
        }
        matches = match_supply_demand_probabilistic(demand, supply, **kwargs)
        self.assertEqual(sum(map(int, matches["count"])), 2**62)
        np.testing.assert_array_equal(
            matches["count"].to_numpy() + remaining(demand, matches, "demand_index"),
            demand["spaces"],
        )
        np.testing.assert_array_equal(remaining(supply, matches, "supply_index"), [0])
        for value in [0, -1, np.inf, np.nan, True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                match_supply_demand_probabilistic(
                    demand, supply, **(kwargs | {"distance_scale": value})
                )
        with self.assertRaises(ValueError):
            match_supply_demand_probabilistic(
                demand, supply, **(kwargs | {"max_candidates": 0})
            )

    def test_empty_and_candidate_limit(self):
        demand = frame([1, 1], [Point(0, 0), Point(0, 0)])
        supply = frame([1, 1], [Point(0, 0), Point(1, 0)])
        kwargs = {
            "demand_col": "spaces",
            "capacity_col": "spaces",
            "max_distance": 2,
            "distance_scale": 1,
            "seed": 1,
        }
        matches = match_supply_demand_probabilistic(
            demand, supply, max_candidates=1, **kwargs
        )
        self.assertEqual(matches["count"].sum(), 1)
        self.assertEqual(remaining(demand, matches, "demand_index").sum(), 1)
        np.testing.assert_array_equal(
            remaining(supply, matches, "supply_index"), [0, 1]
        )
        matches = match_supply_demand_probabilistic(demand, supply.iloc[:0], **kwargs)
        self.assertTrue(matches.empty)
        self.assertEqual(matches["count"].dtype, np.dtype("int64"))
        np.testing.assert_array_equal(
            remaining(demand, matches, "demand_index"), [1, 1]
        )
        self.assertEqual(len(remaining(supply.iloc[:0], matches, "supply_index")), 0)

    def test_original_index_labels_and_duplicates(self):
        demand = frame([1, 0, 2], [Point(0, 0)] * 3, index=["a", "unused", "b"])
        supply = frame([1, 2], [Point(0, 0)] * 2, index=[200, 100])
        kwargs = {
            "demand_col": "spaces",
            "capacity_col": "spaces",
            "max_distance": 0,
            "distance_scale": 1,
            "seed": 42,
        }
        matches = match_supply_demand_probabilistic(demand, supply, **kwargs)
        self.assertEqual(
            matches.columns.tolist(),
            ["demand_index", "supply_index", "distance", "count"],
        )
        self.assertEqual(set(matches["demand_index"]), {"a", "b"})
        self.assertEqual(set(matches["supply_index"]), {100, 200})
        self.assertEqual(
            matches.groupby("demand_index")["count"].sum().to_dict(), {"a": 1, "b": 2}
        )
        np.testing.assert_array_equal(
            remaining(demand, matches, "demand_index"), [0, 0, 0]
        )
        np.testing.assert_array_equal(
            remaining(supply, matches, "supply_index"), [0, 0]
        )
        empty = match_supply_demand_probabilistic(demand, supply.iloc[:0], **kwargs)
        self.assertEqual(empty.columns.tolist(), matches.columns.tolist())

        duplicate_demand = demand.copy()
        duplicate_demand.index = ["a", "a", "b"]
        with self.assertRaisesRegex(ValueError, "demand index must be unique"):
            match_supply_demand_probabilistic(duplicate_demand, supply, **kwargs)
        duplicate_supply = supply.copy()
        duplicate_supply.index = [1, 1]
        with self.assertRaisesRegex(ValueError, "supply index must be unique"):
            match_supply_demand_probabilistic(demand, duplicate_supply, **kwargs)

    def test_multiindex_labels(self):
        import pandas as pd

        demand = frame([1], [Point(0, 0)])
        demand.index = pd.MultiIndex.from_tuples([("parcel", 10)])
        supply = frame([1], [Point(0, 0)], index=["street"])
        matches = match_supply_demand_probabilistic(
            demand,
            supply,
            demand_col="spaces",
            capacity_col="spaces",
            max_distance=0,
            distance_scale=1,
            seed=42,
        )
        self.assertEqual(matches["demand_index"].tolist(), [("parcel", 10)])
        self.assertEqual(matches["supply_index"].tolist(), ["street"])


if __name__ == "__main__":
    unittest.main()
