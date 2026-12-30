import numpy as np
import pandas as pd
import pytest

import urbanvehicles as up


def test_ipf_reaches_both_margins_in_each_zone():
    seed = np.array([[1.0, 2.0], [3.0, 1.0]])
    rows = np.array([[10.0, 30.0], [5.0, 5.0]])
    columns = np.array([[20.0, 20.0], [2.0, 8.0]])
    result = up.ipf(seed, rows, columns)
    np.testing.assert_allclose(result.fitted.sum(axis=2), rows)
    np.testing.assert_allclose(result.fitted.sum(axis=1), columns, rtol=1e-3)
    assert result.error.max() <= 1e-4


def test_ipf_reports_unreachable_targets():
    # households with a garage have a car: at most 2 can have none
    seed = np.array([[1.0, 1.0], [0.0, 1.0]])
    result = up.ipf(seed, np.array([[2.0, 8.0]]), np.array([[6.0, 4.0]]))
    assert result.error[0] == pytest.approx(0.4, abs=1e-3)


def test_ipf_keeps_rows_whose_columns_have_no_target():
    seed = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = up.ipf(seed, np.array([[5.0, 3.0]]), np.array([[8.0, 0.0]]))
    np.testing.assert_allclose(result.fitted[0], [[5, 0], [0, 3]], atol=1e-6)
    assert result.error[0] == pytest.approx(3 / 8, abs=1e-6)


def test_ipf_keeps_row_total_and_rescales_columns():
    result = up.ipf(np.ones((1, 2)), np.array([[10.0]]), np.array([[30.0, 10.0]]))
    np.testing.assert_allclose(result.fitted[0], [[7.5, 2.5]])


def test_garage_classes_spread_places_evenly():
    result = up.garage_classes([4, 4, 2, 2, 0], [3, 6, 5, 20, 3])
    np.testing.assert_array_equal(
        result,
        [[1, 3, 0, 0], [0, 2, 2, 0], [0, 0, 1, 1], [0, 0, 0, 2], [0, 0, 0, 0]],
    )


def test_split_two_plus_matches_codes_of_any_type():
    zones = ["a", "b"]
    result = up.split_two_plus(
        pd.Series([10, 10], zones),
        pd.Series([10, 30], zones),
        pd.Series(["04001", "04001"], zones),
        pd.Series({4001: 110}),
    )
    np.testing.assert_allclose(result.three, [2.5, 7.5])
    np.testing.assert_allclose(result.two + result.three, [10, 30])


def test_split_two_plus_refuses_unmatched_codes():
    one = pd.Series([1], ["a"])
    with pytest.raises(ValueError, match="codes"):
        up.split_two_plus(one, one, pd.Series(["13001"], ["a"]), pd.Series({1: 5}))


def test_draw_is_reproducible_and_respects_zeros():
    shares = [[0.0, 0.5, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0]]
    a = up.draw_households([100, 0], shares, np.random.default_rng(1))
    b = up.draw_households([100, 0], shares, np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    assert a[0].sum() == 100 and a[0, 0] == 0 and a[0, 3] == 0


def test_cars_outside():
    households = np.array([[1, 1, 1, 1], [0, 0, 2, 1]])
    np.testing.assert_array_equal(up.cars_outside(households, [0, 2]), [6, 1])
