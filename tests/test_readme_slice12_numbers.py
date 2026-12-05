"""Numbers quoted in the README's slice 12 section match the committed artifacts."""

import json
from pathlib import Path

import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
SEC = README[README.index("## Slice 12 (t(5) replication"): README.index("## Slice 11 (longer memory")]
DF = pd.read_csv(ROOT / "artifacts" / "slice12_forgetting.csv")
PH = pd.read_csv(ROOT / "artifacts" / "slice12_posthoc_pooled.csv").set_index("scenario")
DEC = json.loads((ROOT / "artifacts" / "slice12_decisions.json").read_text())["decision"]


def test_newest_first_and_run_line():
    assert README.index("## Slice 12 (t(5) replication") < README.index("## Slice 11 (longer memory")
    assert "python scripts/run_slice12.py" in README


def test_main_table():
    m = DF.groupby("scenario").mean(numeric_only=True)
    for sc in ("weekend", "weekend_t3", "weekend_t5"):
        r, x = m.loc[sc], DF[DF.scenario == sc]
        better = int(((x.f999_f1 - x.f995_f1) > 0).sum())
        line = (f"| {sc} | {r.f995_f1:.3f} / {r.f999_f1:.3f} | {better}/30 | {r.f995_precision:.3f} / "
                f"{r.f999_precision:.3f} | {r.f995_recall:.3f} / {r.f999_recall:.3f} | {r.f995_far:.4f} / "
                f"{r.f999_far:.4f} | {r.f995_threshold:.2f} / {r.f999_threshold:.2f} |")
        assert line in SEC, line


def test_claims():
    assert f"to +{DEC['t5_f1_diff']:.3f}" in SEC and f"{DEC['t5_seeds_better']}/30 seeds" in SEC
    assert f"p = {DEC['t5_sign_p']:.3f}" in SEC and f"({DEC['t3_f1_diff']:.3f})" in SEC
    assert f"Gaussian +{DEC['gauss_f1_diff']:.3f}" in SEC and f"t5 FAR {DEC['t5_f999_far']:.4f}" in SEC
    assert f"margin {DEC['guardrail_margin']:.3f}" in SEC
    t5 = DF[DF.scenario == "weekend_t5"]
    d = t5.f999_f1 - t5.f995_f1
    p = ttest_rel(t5.f999_f1, t5.f995_f1, alternative="greater").pvalue
    assert f"(p = {p:.2f};" in SEC and f"sd of {d.std():.3f}" in SEC


def test_posthoc_table():
    for sc, r in PH.iterrows():
        line = (f"| {sc} | {int(r.n_seeds)} | {r.f1_diff:+.3f} | [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | "
                f"{int(r.better)} / {int(r.worse)} |")
        assert line in SEC, line
    t5 = PH.loc["weekend_t5"]
    assert f"recall (+{t5.recall_diff_s12:.3f})" in SEC and f"precision ({t5.precision_diff_s12:.3f})" in SEC
