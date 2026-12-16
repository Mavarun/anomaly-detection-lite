"""Slice 14's pre-registered rules and decision function, fixed before the evaluation seeds ran."""

import pandas as pd

from anomaly_lite import slice13_eval as S13
from anomaly_lite import slice14_eval as S


def test_protocol_fixed_and_seeds_fresh():
    assert S.EVAL_SEEDS == tuple(range(1000, 1060)) and S.ALPHA == 0.05 and S.NONINF == S13.NONINF == 0.01
    assert S.ARMS == {"w200": 200, "w600": 600}
    used = (set(range(900, 930)) | set(range(800, 830)) | set(range(700, 710)) | set(range(600, 610))
            | set(range(500, 510)) | set(range(400, 410)) | set(range(300, 310)) | set(range(150, 159))
            | set(range(100, 106)) | set(range(10)))
    assert not set(S.EVAL_SEEDS) & used
    assert set(S.PREREGISTERED) == {"H1_t3_magnitude", "H2_guardrail", "expectation", "reported_not_decided"}


def _toy(d3, dg=0.0, d5=0.0, far=0.005):
    rows = []
    for i, x in enumerate(d3):
        rows += [{"scenario": "weekend_t3", "seed": i, "w200_f1": 0.5, "w600_f1": 0.5 + x, "w600_far": far, "w200_far": far},
                 {"scenario": "weekend", "seed": i, "w200_f1": 0.7, "w600_f1": 0.7 + dg, "w600_far": 0, "w200_far": 0},
                 {"scenario": "weekend_t5", "seed": i, "w200_f1": 0.6, "w600_f1": 0.6 + d5, "w600_far": 0, "w200_far": 0}]
    return pd.DataFrame(rows)


def test_decision_reads_magnitude_not_counts():
    # few large wins and many small losses: the sign test would fail, the t-test passes
    big = [0.20] * 25 + [-0.01] * 35
    out = S.decide(_toy(big))
    assert out["H1"] and out["t3_seeds_better"] == 25 and out["t3_sign_p"] > 0.05
    assert not S.decide(_toy([0.01, -0.01] * 30))["H1"]  # mean 0: no
    assert not S.decide(_toy(big, dg=-0.011))["checks"]["gauss_noninferior"]
    assert not S.decide(_toy(big, d5=-0.02))["H1"]
    assert not S.decide(_toy(big, far=0.009))["checks"]["t3_far_cap"]
    assert S.decide(_toy(big, dg=-0.0099))["checks"]["gauss_noninferior"]  # just inside the margin


def test_default_window_follows_the_recorded_decision():
    import json
    from pathlib import Path

    from anomaly_lite.streaming import RobustZDetector

    dec = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "slice14_decisions.json").read_text())
    assert RobustZDetector().window == S.ARMS[dec["decision"]["arm"]]
    assert RobustZDetector().min_periods == 150
