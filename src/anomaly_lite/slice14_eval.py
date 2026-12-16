"""Slice 14: slice 13's 600-point robust-scale window, re-tested with a magnitude rule on 60 fresh seeds.

Slice 13's weakness: the 600-point window gave t(3) +0.025 event F1 with a paired bootstrap CI clear of zero, but
its pre-registered bar was a sign test (how often, not how much), which 30 seeds could not pass at that size. It
named the follow-up: a pre-registered magnitude rule (paired CI or t-test) or more seeds, on seeds other than
900-929. Slice 14 does both, with nothing else changed: slice 13's harness, the same two arms, the same
non-inferiority margin and FAR cap.

* Harness: ``slice13_eval.run_slice13_experiment`` unchanged (``harm_dw3`` residual, forgetting 0.995,
  calibration-window 0.5% quantile threshold, event tolerance 20, n = 6000, windows 0.3 / 0.2 / 0.5).
* Seeds: evaluation 1000-1059 (60), fresh. No dev run: the expectation is written from slice 13's spent seeds.
* Rule: a one-sided paired t-test on t(3) instead of the sign test; Gaussian and t(5) non-inferior on the mean
  (margin 0.01); t(3) FAR cap 0.0075. The Gaussian recall loss slice 13 saw (-0.009 mean F1) sits close to the
  margin, so non-inferiority is the risk, not t(3).

:data:`PREREGISTERED` is committed before any evaluation seed runs.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from anomaly_lite.slice6_eval import SCENARIOS6
from anomaly_lite.slice11_eval import FAR_CAP
from anomaly_lite.slice13_eval import ARMS, run_slice13_experiment

EVAL_SEEDS = tuple(range(1000, 1060))
ALPHA = 0.05
NONINF = 0.01

PREREGISTERED = {
    "H1_t3_magnitude": (
        "robust_z's default trailing window switches 200 -> 600 iff, with slice 13's harness over fresh seeds "
        "1000-1059: on 'weekend_t3' mean event-F1(w600 - w200) > 0 AND a one-sided paired t-test (H_a: mean > 0) "
        "gives p < 0.05; AND mean event-F1(w600 - w200) >= -0.01 on Gaussian 'weekend' and on 'weekend_t5'; AND "
        "w600's mean false-alarm rate on normal 'weekend_t3' test points is <= 0.0075."
    ),
    "H2_guardrail": "Under the window H1 picks, robust_z mean F1 on 'weekend_t3' >= mean F1 on 'weekend' - 0.10.",
    "expectation": (
        "Written before the run from slice 13's seeds 900-929 (t3 +0.025, CI [0.001, 0.048]; Gaussian -0.009, CI "
        "[-0.027, 0.010]; t5 +0.033): the t3 t-test passes with 60 seeds if the effect is real (about +0.02), and the "
        "Gaussian non-inferiority is a coin flip because slice 13's mean sat 0.001 inside the margin. Guess: t3 "
        "passes, Gaussian fails narrowly, so H1 fails and robust_z keeps window 200; H2 fails as in slices 6-13."
    ),
    "reported_not_decided": "the sign-test count on t3 (slice 13's rule), precision / recall / threshold / FAR "
                            "per arm, and a pooled 90-seed reading with slice 13's seeds in the post-hoc.",
}


def run_slice14_grid(seeds: Iterable[int] = EVAL_SEEDS, scenarios: Iterable[str] = tuple(SCENARIOS6)) -> pd.DataFrame:
    return pd.DataFrame([run_slice13_experiment(s, sc) for sc in scenarios for s in seeds])


def decide(df: pd.DataFrame) -> dict:
    from scipy.stats import ttest_rel

    from anomaly_lite.slice12_eval import sign_test_p

    d = df.set_index(["scenario", "seed"])
    t3, t5, g = d.loc["weekend_t3"], d.loc["weekend_t5"], d.loc["weekend"]
    d3 = (t3.w600_f1 - t3.w200_f1).to_numpy()
    d5 = (t5.w600_f1 - t5.w200_f1).to_numpy()
    dg = (g.w600_f1 - g.w200_f1).to_numpy()
    p = float(ttest_rel(t3.w600_f1, t3.w200_f1, alternative="greater").pvalue)
    far = float(t3.w600_far.mean())
    checks = {"t3_mean_up": bool(d3.mean() > 0), "t3_ttest": bool(p < ALPHA),
              "gauss_noninferior": bool(dg.mean() >= -NONINF), "t5_noninferior": bool(d5.mean() >= -NONINF),
              "t3_far_cap": bool(far <= FAR_CAP)}
    h1 = all(checks.values())
    arm = "w600" if h1 else "w200"
    t3_f1, g_f1 = float(t3[f"{arm}_f1"].mean()), float(g[f"{arm}_f1"].mean())
    return {"H1": h1, "checks": checks, "t3_f1_diff": float(d3.mean()), "t3_ttest_p": p,
            "t3_seeds_better": int((d3 > 0).sum()), "t3_seeds_worse": int((d3 < 0).sum()),
            "t3_sign_p": sign_test_p(d3), "t3_w600_far": far, "t3_w200_far": float(t3.w200_far.mean()),
            "gauss_f1_diff": float(dg.mean()), "t5_f1_diff": float(d5.mean()), "arm": arm, "t3_f1": t3_f1,
            "gauss_f1": g_f1, "guardrail_margin": t3_f1 - (g_f1 - 0.10), "H2": bool(t3_f1 >= g_f1 - 0.10)}


def posthoc(df14: pd.DataFrame, df13: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> dict:
    """Post-hoc, decides nothing: (a) per stream, mean event-F1(w600 - w200) with a percentile bootstrap 95% CI on
    slice 14's 60 seeds and pooled with slice 13's 30 (90 seeds), plus precision / recall changes; (b) the guardrail
    margin under w600 split into the t3 gain and the Gaussian loss, and the margin w600 would give if Gaussian F1 had
    stayed at its w200 level."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, df in (("slice14", df14), ("pooled90", pd.concat([df13, df14], ignore_index=True))):
        for sc, g in df.groupby("scenario", sort=True):
            d = (g.w600_f1 - g.w200_f1).to_numpy()
            boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append({"seeds": name, "scenario": sc, "n_seeds": len(d), "f1_diff": float(d.mean()),
                         "ci_lo": float(lo), "ci_hi": float(hi),
                         "precision_diff": float((g.w600_precision - g.w200_precision).mean()),
                         "recall_diff": float((g.w600_recall - g.w200_recall).mean())})
    m = df14.groupby("scenario")[["w200_f1", "w600_f1"]].mean()
    t3_gain = float(m.loc["weekend_t3", "w600_f1"] - m.loc["weekend_t3", "w200_f1"])
    g_loss = float(m.loc["weekend", "w600_f1"] - m.loc["weekend", "w200_f1"])
    margin = lambda t3, g: float(t3 - (g - 0.10))  # noqa: E731
    return {"table": rows,
            "guardrail": {"margin_w200": margin(m.loc["weekend_t3", "w200_f1"], m.loc["weekend", "w200_f1"]),
                          "margin_w600": margin(m.loc["weekend_t3", "w600_f1"], m.loc["weekend", "w600_f1"]),
                          "t3_gain": t3_gain, "gauss_change": g_loss,
                          "margin_w600_if_gauss_unchanged": margin(m.loc["weekend_t3", "w600_f1"],
                                                                   m.loc["weekend", "w200_f1"])}}
