"""Slice 14's post-hoc reading (decides nothing) recomputes from the committed csvs."""

import json
from pathlib import Path

import pandas as pd

from anomaly_lite import slice14_eval as S

ART = Path(__file__).resolve().parents[1] / "artifacts"


def _ph():
    return S.posthoc(pd.read_csv(ART / "slice14_scale_window.csv"), pd.read_csv(ART / "slice13_scale_window.csv"))


def test_posthoc_recomputes_and_reads():
    got, ref = _ph(), json.loads((ART / "slice14_posthoc.json").read_text())
    assert got == ref
    t = pd.DataFrame(got["table"]).set_index(["seeds", "scenario"])
    # heavy tails: the CI clears zero on both heavy-tailed streams, on 60 and on all 90 seeds
    for s in ("slice14", "pooled90"):
        assert t.loc[(s, "weekend_t3"), "ci_lo"] > 0 and t.loc[(s, "weekend_t5"), "ci_lo"] > 0
        g = t.loc[(s, "weekend")]
        # Gaussian: the CI straddles zero and its lower end is below the -0.01 margin, so the CI alone does not
        # show non-inferiority (the pre-registered rule read the mean); the loss is recall
        assert g.ci_lo < -S.NONINF < g.f1_diff < 0 < g.ci_hi and g.recall_diff < 0
    assert t.loc[("pooled90", "weekend_t3"), "n_seeds"] == 90


def test_guardrail_pass_needs_the_gaussian_loss():
    g = _ph()["guardrail"]
    assert g["margin_w200"] < -0.03 < 0 < g["margin_w600"] < 0.002
    assert abs(g["margin_w600"] - g["margin_w200"] - (g["t3_gain"] - g["gauss_change"])) < 1e-9
    assert g["margin_w600_if_gauss_unchanged"] < 0
