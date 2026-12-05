"""Slice 12's post-hoc pooled reading (decides nothing) recomputes from the committed csvs."""

from pathlib import Path

import pandas as pd

from anomaly_lite import slice12_eval as S

ART = Path(__file__).resolve().parents[1] / "artifacts"


def test_pooled_recomputes_and_reads():
    got = S.posthoc_pooled(pd.read_csv(ART / "slice11_forgetting.csv"), pd.read_csv(ART / "slice12_forgetting.csv"))
    ref = pd.read_csv(ART / "slice12_posthoc_pooled.csv")
    pd.testing.assert_frame_equal(got.round(6), ref, check_dtype=False)
    r = got.set_index("scenario")
    assert (r.n_seeds == 40).all()
    # every pooled CI straddles zero: no stream shows a detectable F1 effect at 40 seeds
    assert ((r.ci_lo < 0) & (r.ci_hi > 0)).all()
    # on t5 the F1 change is recall bought with precision, not a cleaner residual
    t5 = r.loc["weekend_t5"]
    assert t5.recall_diff_s12 > 0 > t5.precision_diff_s12


def test_bootstrap_is_seeded():
    df = pd.DataFrame({"scenario": ["a"] * 4, "seed": range(4), "f995_f1": [0.5] * 4, "f999_f1": [0.6, 0.4, 0.7, 0.5],
                       "f995_precision": [0.5] * 4, "f999_precision": [0.5] * 4, "f995_recall": [0.5] * 4,
                       "f999_recall": [0.5] * 4})
    a, b = S.posthoc_pooled(df, df), S.posthoc_pooled(df, df)
    pd.testing.assert_frame_equal(a, b)
