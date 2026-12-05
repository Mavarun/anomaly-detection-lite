"""Slice 12's committed artifacts recompute from one seed, and the decision follows from the grid."""

import json
from pathlib import Path

import pandas as pd

from anomaly_lite import slice12_eval as S

ART = Path(__file__).resolve().parents[1] / "artifacts"
DF = pd.read_csv(ART / "slice12_forgetting.csv")
DEC = json.loads((ART / "slice12_decisions.json").read_text())


def test_grid_shape_and_decision():
    assert len(DF) == 90 and set(DF.seed) == set(S.EVAL_SEEDS)
    assert set(DF.scenario) == {"weekend", "weekend_t3", "weekend_t5"}
    assert DEC["preregistered"] == S.PREREGISTERED
    got = S.decide(DF)
    for k, v in DEC["decision"].items():
        assert got[k] == v if isinstance(v, (bool, str, int)) else abs(got[k] - v) < 1e-5, k


def test_reading():
    d = DEC["decision"]
    assert not d["H1"] and d["arm"] == "f995" and not d["H2"]
    assert d["t5_seeds_better"] == 19 and d["t5_seeds_worse"] == 11 and d["t5_sign_p"] > S.ALPHA
    assert 0 < d["t5_f1_diff"] < 0.01  # the slice-11 +0.031 shrinks to under a third
    assert d["t3_f1_diff"] < -S.NONINF  # and t3 non-inferiority fails on its own as well
    assert d["t5_f999_far"] <= S.FAR_CAP


def test_one_seed_recomputes():
    row = S.run_slice12_experiment(800, "weekend_t5")
    ref = DF[(DF.seed == 800) & (DF.scenario == "weekend_t5")].iloc[0]
    for k in ("f995_f1", "f999_f1", "f999_precision", "f999_recall", "f999_far"):
        assert abs(row[k] - ref[k]) < 1e-6, k
