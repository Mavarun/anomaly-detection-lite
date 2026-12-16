"""Slice 13's pre-registered rules and decision function, fixed before the evaluation seeds ran."""

import numpy as np
import pandas as pd

from anomaly_lite import slice13_eval as S
from anomaly_lite.streaming import RobustZDetector


def test_protocol_fixed():
    assert S.ARMS == {"w200": 200, "w600": 600} and S.FORGETTING == 0.995
    assert S.EVAL_SEEDS == tuple(range(900, 930)) and not set(S.EVAL_SEEDS) & set(S.DEV_SEEDS)
    assert S.MIN_BETTER == 20 and S.ALPHA == 0.05 and S.NONINF == 0.01 and S.FAR_CAP == 0.0075
    assert set(S.PREREGISTERED) == {"H1_t3_scale_window", "H2_guardrail", "expectation", "reported_not_decided"}
    used = (set(range(800, 830)) | set(range(700, 710)) | set(range(600, 610)) | set(range(500, 510))
            | set(range(400, 410)) | set(range(300, 310)) | set(range(150, 156)) | set(range(100, 106)))
    assert not set(S.EVAL_SEEDS) & used and not set(S.DEV_SEEDS) & used


def test_baseline_arm_is_pinned_and_slice14_moved_the_default():
    # slice 13 ran with the then-default 200 pinned explicitly; slice 14's H1 pass moved the default to 600
    import json
    from pathlib import Path

    dec = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "slice14_decisions.json").read_text())
    assert dec["decision"]["H1"] and RobustZDetector().window == S.ARMS[dec["decision"]["arm"]] == 600
    assert RobustZDetector(window=S.ARMS["w200"]).min_periods == 50


def test_scale_matches_the_detector():
    rng = np.random.default_rng(0)
    r = rng.standard_t(3, 900)
    s, z = S._scale(r, 200), RobustZDetector(window=200).score(r)
    med = pd.Series(r).shift(1).rolling(200, min_periods=50).median().to_numpy()
    ok = np.isfinite(s)
    assert np.allclose(z[ok], np.abs(r[ok] - med[ok]) / np.clip(s[ok], 1e-9, None))


def _toy(d3, dg=0.0, d5=0.0, far=0.005):
    rows = []
    for i, x in enumerate(d3):
        rows += [{"scenario": "weekend_t3", "seed": i, "w200_f1": 0.5, "w600_f1": 0.5 + x, "w600_far": far, "w200_far": far},
                 {"scenario": "weekend", "seed": i, "w200_f1": 0.7, "w600_f1": 0.7 + dg, "w600_far": 0, "w200_far": 0},
                 {"scenario": "weekend_t5", "seed": i, "w200_f1": 0.6, "w600_f1": 0.6 + d5, "w600_far": 0, "w200_far": 0}]
    return pd.DataFrame(rows)


def test_decision_needs_every_part():
    win = [0.05] * 22 + [-0.01] * 8
    assert S.decide(_toy(win))["H1"]
    assert not S.decide(_toy([0.05] * 19 + [-0.01] * 11))["H1"]  # 19 of 30 is one short
    assert not S.decide(_toy(win, dg=-0.02))["H1"]  # Gaussian hurt
    assert not S.decide(_toy(win, d5=-0.02))["H1"]  # t5 hurt
    assert not S.decide(_toy(win, far=0.009))["H1"]  # FAR cap
