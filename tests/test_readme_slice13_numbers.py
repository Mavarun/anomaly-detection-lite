"""Numbers quoted in the README's slice 13 section match the committed artifacts."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
SEC = README[README.index("## Slice 13 (longer robust-scale window)"): README.index("## Slice 12 (t(5) replication")]
DF = pd.read_csv(ROOT / "artifacts" / "slice13_scale_window.csv")
PH = pd.read_csv(ROOT / "artifacts" / "slice13_posthoc.csv").set_index("scenario")
DEC = json.loads((ROOT / "artifacts" / "slice13_decisions.json").read_text())["decision"]


def test_newest_first_and_run_line():
    assert README.index("## Slice 13 (longer robust-scale window)") < README.index("## Slice 12 (t(5) replication")
    assert "python scripts/run_slice13.py" in README


def test_main_table():
    m = DF.groupby("scenario").mean(numeric_only=True)
    for sc in ("weekend", "weekend_t3", "weekend_t5"):
        r, x = m.loc[sc], DF[DF.scenario == sc]
        better = int(((x.w600_f1 - x.w200_f1) > 0).sum())
        line = (f"| {sc} | {r.w200_f1:.3f} / {r.w600_f1:.3f} | {better}/30 | {r.w200_precision:.3f} / "
                f"{r.w600_precision:.3f} | {r.w200_recall:.3f} / {r.w600_recall:.3f} | {r.w200_far:.4f} / "
                f"{r.w600_far:.4f} | {r.w200_threshold:.2f} / {r.w600_threshold:.2f} | {r.w200_scale_cv:.3f} / "
                f"{r.w600_scale_cv:.3f} |")
        assert line in SEC, line


def test_claims():
    assert f"the mean gain is +{DEC['t3_f1_diff']:.3f}" in SEC and f"only {DEC['t3_seeds_better']}/30" in SEC
    assert f"p = {DEC['t3_sign_p']:.3f}" in SEC and f"Gaussian {DEC['gauss_f1_diff']:.3f}" in SEC
    assert f"t5 +{DEC['t5_f1_diff']:.3f}" in SEC and f"t3 FAR {DEC['t3_w600_far']:.4f}" in SEC
    assert f"margin {DEC['guardrail_margin']:.3f}" in SEC
    assert not DEC["H1"] and not DEC["H2"]


def test_posthoc_table():
    for sc in ("weekend", "weekend_t3", "weekend_t5"):
        r = PH.loc[sc]
        line = (f"| {sc} | {r.f1_diff:+.3f} | [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {r.precision_diff:+.3f} | "
                f"{r.recall_diff:+.3f} | {r.threshold_diff:+.2f} |")
        assert line in SEC, line
    assert f"met by +{PH.guardrail_margin_w600.iloc[0]:.5f}" in SEC
