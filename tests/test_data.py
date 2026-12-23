import numpy as np
import pandas as pd
import pytest

from synthpriv.data import acs_filter, encode, make_splits, member_mask, one_per_household
from synthpriv.schema import Schema, cat, num, uci_schema


def test_filter_bounds_are_strict():
    df = pd.DataFrame({"AGEP": [16, 17, 40, 40, 40], "PINCP": [500, 101, 100, 500, 500],
                       "WKHP": [40, 1, 40, np.nan, 40], "PWGTP": [1, 1, 1, 1, 0]})
    assert acs_filter(df).index.tolist() == [1]


def test_one_row_per_household():
    df = pd.DataFrame({"SERIALNO": ["a", "a", "b", "c", "c", "c"], "v": range(6)})
    kept = one_per_household(df, np.random.default_rng(0))
    assert sorted(kept["SERIALNO"]) == ["a", "b", "c"]


def test_household_choice_is_not_always_the_first_person():
    df = pd.DataFrame({"SERIALNO": np.repeat(np.arange(500), 2), "v": np.tile([0, 1], 500)})
    assert 0.4 < one_per_household(df, np.random.default_rng(1))["v"].mean() < 0.6


def test_encode_positions_and_unknown_values():
    s = Schema((cat("c", (3, 5, 9)), num("n", range(5), [0, 2])), "c", "c", "c")
    assert encode(pd.DataFrame({"c": [9, 3], "n": [1, 4]}), s).tolist() == [[2, 1], [0, 4]]
    with pytest.raises(ValueError):
        encode(pd.DataFrame({"c": [4], "n": [1]}), s)
    with pytest.raises(ValueError):
        encode(pd.DataFrame({"c": [3], "n": [np.nan]}), s)


def test_splits_do_not_overlap():
    s = make_splits(np.arange(100)[:, None], pool=50, test=20, null=10, reserve=30)
    parts = [set(p.ravel()) for p in (s.pool, s.test, s.null)]
    assert [len(p) for p in parts] == [50, 20, 10]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])


def test_splits_refuse_a_short_table():
    with pytest.raises(ValueError):
        make_splits(np.zeros((99, 1)), 50, 20, 10, 30)


def test_member_mask_is_half_and_reproducible():
    a, b, c = (member_mask(1000, [1, f]) for f in (0, 0, 1))
    assert a.sum() == 500 and (a == b).all() and (a != c).any()


def test_fine_and_coarse_bins_cover_the_range():
    for c in uci_schema().columns:
        assert len(c.coarse) == c.n_fine
        assert sorted(set(c.coarse)) == list(range(c.n_coarse))
    bill = uci_schema().columns[uci_schema().index("BILL_AMT1")]
    assert bill.to_fine(np.array([-1e9, 1e9])).tolist() == [0, bill.n_fine - 1]
    assert bill.to_fine(np.array([0.0, 0.5, 1.0])).tolist() == [3, 3, 4]
