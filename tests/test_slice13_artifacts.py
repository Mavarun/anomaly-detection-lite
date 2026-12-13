"""Slice 13's committed artifacts recompute from one seed, and the decision follows from the grid."""

import json
from pathlib import Path

import pandas as pd

from anomaly_lite import slice13_eval as S

ART = Path(__file__).resolve().parents[1] / "artifacts"
DF = pd.read_csv(ART / "slice13_scale_window.csv")
DEC = json.loads((ART / "slice13_decisions.json").read_text())


def test_grid_shape_and_decision():
    assert len(DF) == 90 and set(DF.seed) == set(S.EVAL_SEEDS)
    assert set(DF.scenario) == {"weekend", "weekend_t3", "weekend_t5"}
    assert DEC["preregistered"] == S.PREREGISTERED
    got = S.decide(DF)
    for k, v in DEC["decision"].items():
        assert got[k] == v if isinstance(v, (bool, str, int)) else abs(got[k] - v) < 1e-5, k


def test_reading():
    d = DEC["decision"]
    assert not d["H1"] and d["arm"] == "w200" and not d["H2"]
    assert d["t3_seeds_better"] == 18 and d["t3_seeds_worse"] == 12 and d["t3_sign_p"] > S.ALPHA
    assert 0.02 < d["t3_f1_diff"] < 0.03  # a positive mean that misses the seed count and the sign test
    assert d["gauss_f1_diff"] >= -S.NONINF and d["t5_f1_diff"] > 0 and d["t3_w600_far"] <= S.FAR_CAP


def test_scale_noise_halves():
    m = DF.groupby("scenario")[["w200_scale_cv", "w600_scale_cv"]].mean()
    assert (m.w600_scale_cv < 0.6 * m.w200_scale_cv).all()


def test_one_seed_recomputes():
    row = S.run_slice13_experiment(900, "weekend_t3", with_scale=True)
    ref = DF[(DF.seed == 900) & (DF.scenario == "weekend_t3")].iloc[0]
    for k in ("w200_f1", "w600_f1", "w600_precision", "w600_recall", "w600_far", "w600_scale_cv"):
        assert abs(row[k] - ref[k]) < 1e-6, k
