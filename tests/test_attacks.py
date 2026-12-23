import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from conftest import simulate
from synthpriv.analysis import bootstrap_advantage, weighted_ap
from synthpriv.attacks import (advantage, auc, calibrated_scores, record_features, tpr_at_fpr,
                               verbatim, weighted_auc)
from synthpriv.data import member_mask
from synthpriv.distance import dcr_nndr
from synthpriv.evaluate import calibration_error, cramers_v, scores


def test_auc_matches_reference_with_ties():
    rng = np.random.default_rng(0)
    s, y = rng.integers(0, 8, 400).astype(float), rng.random(400) < 0.4
    assert auc(s, y) == pytest.approx(roc_auc_score(y, s))
    w = rng.integers(0, 4, (5, 400))
    got = weighted_auc(s, y, w)
    for i in range(5):
        assert got[i] == pytest.approx(roc_auc_score(y, s, sample_weight=w[i]))


def test_weighted_ap_matches_reference_with_ties():
    rng = np.random.default_rng(1)
    s, y = rng.integers(0, 30, 400) / 30, rng.random(400) < 0.3
    w = rng.integers(0, 4, (4, 400))
    got = weighted_ap(s, y, w)
    for i in range(4):
        assert got[i] == pytest.approx(average_precision_score(y, s, sample_weight=w[i]))


def test_advantage_can_be_negative():
    assert advantage(np.array([0.0, 1.0]), np.array([True, False])) == -1.0


def test_tpr_at_fpr():
    s = np.concatenate([np.arange(100), [98.5, 200, 201, 50]])
    y = np.arange(104) >= 100
    assert tpr_at_fpr(s, y, 0.01) == 0.5


def test_distance_by_hand(schema, metric):
    a = np.array([[30.0, 1, 0, 0, 1]])
    b = a.copy()
    b[0, 1], b[0, 4] = 2, 0
    ta, tb = metric.transform(a), metric.transform(b)
    assert metric.pairwise(ta, ta)[0, 0] == 0
    assert metric.pairwise(ta, tb)[0, 0] == pytest.approx(2 / 5)


def test_nearest_does_not_depend_on_chunk(metric, table):
    t = metric.transform(table)
    assert np.allclose(metric.nearest(t, t, 3, chunk=77), metric.nearest(t, t, 3, chunk=5000))


def test_dcr_of_copied_rows_is_zero(metric, table):
    t = metric.transform(table)
    dcr, _, zero = dcr_nndr(metric, t, t)
    assert dcr == 0 and zero == 1


def test_verbatim(table):
    hit = verbatim(table[:10], table[5:20])
    assert hit[5:].all()


def _shadow_run(schema, metric, release, fits=24, n=600):
    pool = simulate(n, 5)
    t = metric.transform(pool)
    masks = np.stack([member_mask(n, [9, f]) for f in range(fits)])
    feats = np.stack([record_features(schema, metric, pool, t, release(pool, masks[f], f)) for f in range(fits)])
    return feats, masks


def test_attack_finds_the_positive_control(schema, metric):
    feats, masks = _shadow_run(schema, metric, lambda p, m, f: p[m])
    adv = [advantage(calibrated_scores(feats[k], feats, masks, k), masks[k]) for k in range(4)]
    assert min(adv) > 0.9


def test_attack_is_centred_on_zero_without_a_signal(schema, metric):
    feats, masks = _shadow_run(schema, metric, lambda p, m, f: simulate(300, 1000 + f))
    adv = [advantage(calibrated_scores(feats[k], feats, masks, k), masks[k]) for k in range(24)]
    assert abs(np.mean(adv)) < 4 * np.std(adv) / np.sqrt(24)
    assert min(adv) < 0 < max(adv)


def test_target_fit_is_left_out_of_its_own_calibration(schema, metric):
    feats, masks = _shadow_run(schema, metric, lambda p, m, f: p[m], fits=8, n=200)
    changed = feats.copy()
    changed[2] = 0
    a = calibrated_scores(feats[2], feats, masks, 2)
    b = calibrated_scores(feats[2], changed, masks, 2)
    assert np.allclose(a, b)


def test_bootstrap_interval_covers_the_estimate():
    rng = np.random.default_rng(0)
    y = np.stack([member_mask(500, [f]) for f in range(12)])
    s = y * 0.5 + rng.normal(size=y.shape)
    est, draws = bootstrap_advantage(s, y, 200, 1)
    assert np.quantile(draws, 0.025) < est < np.quantile(draws, 0.975)


def test_scores_and_calibration():
    y = np.array([0, 0, 1, 1])
    assert scores(y, np.array([0.0, 0, 1, 1])) == {
        "roc_auc": 1.0, "pr_auc": 1.0, "brier": 0.0, "calibration_error": 0.0}
    assert calibration_error(y, np.full(4, 0.75)) == pytest.approx(0.25)


def test_cramers_v_ends():
    assert cramers_v(np.diag([5.0, 5, 5])) == pytest.approx(1)
    assert cramers_v(np.ones((3, 3))) == pytest.approx(0)
    assert cramers_v(np.array([[4.0, 0], [6, 0]])) == 0
