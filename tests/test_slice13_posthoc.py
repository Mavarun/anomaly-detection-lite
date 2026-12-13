"""Slice 13's post-hoc reading (decides nothing) recomputes from the committed csv."""

from pathlib import Path

import pandas as pd

from anomaly_lite import slice13_eval as S

ART = Path(__file__).resolve().parents[1] / "artifacts"


def test_posthoc_recomputes_and_reads():
    got = S.posthoc(pd.read_csv(ART / "slice13_scale_window.csv"))
    ref = pd.read_csv(ART / "slice13_posthoc.csv")
    pd.testing.assert_frame_equal(got.round(6), ref, check_dtype=False)
    r = got.set_index("scenario")
    # heavy tails: the paired CI excludes zero on t3 and t5 even though t3 missed the pre-registered seed count
    assert r.loc["weekend_t3", "ci_lo"] > 0 and r.loc["weekend_t5", "ci_lo"] > 0
    # Gaussian: CI straddles zero; the longer window trades recall for precision there
    g = r.loc["weekend"]
    assert g.ci_lo < 0 < g.ci_hi and g.recall_diff < 0 < g.precision_diff
    # on t3 the threshold falls (a steadier scale needs a lower 0.5% quantile)
    assert r.loc["weekend_t3", "threshold_diff"] < -0.2
    # the guardrail line under w600 is met by a hair only because Gaussian F1 falls as t3 F1 rises
    assert 0 <= g.guardrail_margin_w600 < 0.001 and g.guardrail_margin_w200 < -0.03


def test_bootstrap_is_seeded():
    df = pd.read_csv(ART / "slice13_scale_window.csv")
    pd.testing.assert_frame_equal(S.posthoc(df), S.posthoc(df))
