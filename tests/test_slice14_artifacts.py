"""Slice 14's committed artifacts recompute from one seed, and the decision follows from the grid."""

import json
from pathlib import Path

import pandas as pd

from anomaly_lite import slice13_eval as S13
from anomaly_lite import slice14_eval as S

ART = Path(__file__).resolve().parents[1] / "artifacts"
DF = pd.read_csv(ART / "slice14_scale_window.csv")
DEC = json.loads((ART / "slice14_decisions.json").read_text())


def test_grid_shape_and_decision():
    assert len(DF) == 180 and set(DF.seed) == set(S.EVAL_SEEDS)
    assert set(DF.scenario) == {"weekend", "weekend_t3", "weekend_t5"}
    assert DEC["preregistered"] == S.PREREGISTERED
    got = S.decide(DF)
    for k, v in DEC["decision"].items():
        if isinstance(v, dict):
            assert got[k] == v, k
        else:
            assert got[k] == v if isinstance(v, (bool, str, int)) else abs(got[k] - v) < 1e-5, k


def test_reading():
    d = DEC["decision"]
    assert d["H1"] and d["arm"] == "w600" and all(d["checks"].values())
    assert 0.025 < d["t3_f1_diff"] < 0.03 and d["t3_ttest_p"] < 0.01
    assert (d["t3_seeds_better"], d["t3_seeds_worse"]) == (41, 18)
    # Gaussian stays inside the margin but still loses F1, as on slice 13's seeds
    assert -S.NONINF <= d["gauss_f1_diff"] < 0 and d["t5_f1_diff"] > 0
    # H2 passes for the first time in slices 6-14, by a hair
    assert d["H2"] and 0 < d["guardrail_margin"] < 0.002


def test_one_seed_recomputes():
    row = S13.run_slice13_experiment(1000, "weekend_t3")
    ref = DF[(DF.seed == 1000) & (DF.scenario == "weekend_t3")].iloc[0]
    for k in ("w200_f1", "w600_f1", "w600_precision", "w600_recall", "w600_far", "w600_threshold"):
        assert abs(row[k] - ref[k]) < 1e-5, k
