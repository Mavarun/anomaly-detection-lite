"""Numbers quoted in the README's slice 14 section match the committed artifacts."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
SEC = README[README.index("## Slice 14 (scale window, magnitude rule)"): README.index("## Slice 13 (longer robust-scale window)")]
FLAT = " ".join(SEC.split())
DF = pd.read_csv(ROOT / "artifacts" / "slice14_scale_window.csv")
PH = json.loads((ROOT / "artifacts" / "slice14_posthoc.json").read_text())
DEC = json.loads((ROOT / "artifacts" / "slice14_decisions.json").read_text())["decision"]


def test_newest_first_and_run_line():
    assert README.index("## Slice 14 (scale window") < README.index("## Slice 13 (longer robust-scale window)")
    assert "python scripts/run_slice14.py" in README


def test_main_table():
    m = DF.groupby("scenario").mean(numeric_only=True)
    for sc in ("weekend", "weekend_t3", "weekend_t5"):
        r, x = m.loc[sc], DF[DF.scenario == sc]
        d = x.w600_f1 - x.w200_f1
        row = (f"| {sc} | {r.w200_f1:.3f} / {r.w600_f1:.3f} | {(d > 0).sum()} / {(d < 0).sum()} | "
               f"{r.w200_precision:.3f} / {r.w600_precision:.3f} | {r.w200_recall:.3f} / {r.w600_recall:.3f} | "
               f"{r.w200_far:.4f} / {r.w600_far:.4f} | {r.w200_threshold:.2f} / {r.w600_threshold:.2f} |")
        assert row in SEC, row


def test_decision_prose():
    assert DEC["H1"] and DEC["H2"]
    assert f"On t3 the mean gain is +{DEC['t3_f1_diff']:.3f} (paired t-test p = {DEC['t3_ttest_p']:.4f}" in FLAT
    assert f"{DEC['t3_seeds_better']} of 60 seeds better, p = {DEC['t3_sign_p']:.4f}" in FLAT
    assert f"Gaussian {DEC['gauss_f1_diff']:.3f} (inside the 0.01 margin), t5 +{DEC['t5_f1_diff']:.3f}" in FLAT
    assert f"t3 FAR {DEC['t3_w600_far']:.4f}" in FLAT
    assert f"by +{DEC['guardrail_margin']:.4f} (w200: {PH['guardrail']['margin_w200']:.3f})" in FLAT


def test_posthoc():
    for r in PH["table"]:
        lab = "60 (1000-1059)" if r["seeds"] == "slice14" else "90 (+ 900-929)"
        row = (f"| {lab} | {r['scenario']} | {r['f1_diff']:+.3f} | [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] | "
               f"{r['precision_diff']:+.3f} | {r['recall_diff']:+.3f} |")
        assert row in SEC, row
    g = PH["guardrail"]
    assert (f"moves from {g['margin_w200']:.3f} to +{g['margin_w600']:.4f} as the t3 gain (+{g['t3_gain']:.3f}) plus "
            f"the Gaussian loss ({g['gauss_change']:.3f})") in FLAT
    assert f"With Gaussian F1 unchanged it would be {g['margin_w600_if_gauss_unchanged']:.4f}" in FLAT
