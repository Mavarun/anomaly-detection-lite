"""Slice 12's pre-registered rules and decision function, fixed before the evaluation seeds ran."""

import pandas as pd

from anomaly_lite import slice12_eval as S


def test_protocol_fixed():
    assert S.EVAL_SEEDS == tuple(range(800, 830)) and not set(S.EVAL_SEEDS) & set(S.DEV_SEEDS)
    assert S.MIN_BETTER == 20 and S.ALPHA == 0.05 and S.NONINF == 0.01 and S.FAR_CAP == 0.0075
    assert set(S.PREREGISTERED) == {"H1_t5_replication", "H2_guardrail", "expectation", "reported_not_decided"}
    used = set(range(700, 710)) | set(range(600, 610)) | set(range(300, 310)) | set(range(150, 153))
    assert not set(S.EVAL_SEEDS) & used and not set(S.DEV_SEEDS) & used


def _df(t5, g=None, t3=None, far=0.005):
    g = g if g is not None else [(0.80, 0.80)] * 30
    t3 = t3 if t3 is not None else [(0.70, 0.70)] * 30
    rows = []
    for sc, pairs in (("weekend_t5", t5), ("weekend", g), ("weekend_t3", t3)):
        for i, (a, b) in enumerate(pairs):
            rows.append({"scenario": sc, "seed": i, "f995_f1": a, "f999_f1": b, "f995_far": far, "f999_far": far})
    return pd.DataFrame(rows)


def test_sign_test():
    import numpy as np
    assert 0.04 < S.sign_test_p(np.array([1.0] * 20 + [-1.0] * 10)) < 0.05  # 20/30 is just inside the line
    assert S.sign_test_p(np.array([1.0] * 19 + [-1.0] * 11)) > 0.05
    assert S.sign_test_p(np.zeros(5)) == 1.0
    assert S.sign_test_p(np.array([1.0] * 22 + [-1.0] * 8)) < 0.01


def test_decide_passes_and_each_failure():
    good = [(0.70, 0.73)] * 22 + [(0.70, 0.69)] * 8
    r = S.decide(_df(good))
    assert r["H1"] and r["arm"] == "f999" and r["t5_seeds_better"] == 22 and r["t5_sign_p"] < 0.05
    assert not S.decide(_df([(0.70, 0.80)] * 19 + [(0.70, 0.69)] * 11))["H1"]  # mean up, too few seeds
    assert not S.decide(_df(good, g=[(0.80, 0.785)] * 30))["H1"]  # Gaussian non-inferiority
    assert not S.decide(_df(good, t3=[(0.70, 0.685)] * 30))["H1"]  # t3 non-inferiority
    assert not S.decide(_df(good, far=0.008))["H1"]


def test_one_cell_runs_and_matches_slice11_harness():
    from anomaly_lite import slice11_eval as S11
    row, ref = S.run_slice12_experiment(153, "weekend_t5"), S11.run_slice11_experiment(153, "weekend_t5")
    assert round(row["f995_f1"], 3) == 0.790 and round(row["f999_f1"], 3) == 0.526
    for k in ("f995_f1", "f999_f1", "f995_threshold", "f999_threshold", "f995_far", "f999_far"):
        assert abs(row[k] - ref[k]) < 1e-12, k
    assert 0 <= row["f999_precision"] <= 1 and 0 <= row["f999_recall"] <= 1
