"""Slice 12: does slice 11's t(5) gain from a longer de-seasonaliser memory replicate?

Slice 11 tested ``forgetting = 0.999`` against the shipped ``0.995`` for the weekly harmonic
de-seasonaliser and decided only on t(3) noise (H1 failed: one seed carried the mean). Its
*reported, not decided* t(5) column gained +0.031 event F1 on 8 of 10 seeds, and its weakness
section said that would need its own pre-registered test on fresh seeds. This slice is that test.

* Harness: slice 11's, unchanged (robust_z on the ``harm_dw3`` residual, calibration-window
  0.5% quantile threshold, event tolerance 20). Each row also keeps event precision / recall so
  the source of any F1 change can be read afterwards.
* Seeds: evaluation 800-829 (30, three times slice 11's), fresh. Dev seeds 153-155 were run once
  to write the expectation (t5 F1 0.790/0.694/0.837 -> 0.526/0.724/0.814; Gaussian 0.897/0.847/
  0.870 -> 0.855/0.851/0.762; t3 0.932/0.609/0.763 -> 0.777/0.645/0.650).
* Because a default applies to every stream, a t(5) win only ships if the Gaussian and t(3)
  streams are not hurt (non-inferiority margin 0.01 F1).

:data:`PREREGISTERED` was committed before any evaluation seed ran.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from anomaly_lite.drift_eval import _metrics
from anomaly_lite.slice5_eval import residuals5
from anomaly_lite.slice6_eval import SCENARIOS6
from anomaly_lite.slice11_eval import ARMS, FAR_CAP, RATE
from anomaly_lite.stream_data import contiguous_windows, make_drifting_stream
from anomaly_lite.streaming import RobustZDetector
from anomaly_lite.thresholds import false_alarm_threshold

EVAL_SEEDS = tuple(range(800, 830))
DEV_SEEDS = (153, 154, 155)
MIN_BETTER = 20
ALPHA = 0.05
NONINF = 0.01

PREREGISTERED = {
    "H1_t5_replication": (
        "The weekly de-seasonaliser's default forgetting switches 0.995 -> 0.999 iff, with robust_z and the "
        "calibration-window quantile threshold over fresh seeds 800-829: on 'weekend_t5' mean event-F1(f999 - f995) "
        "> 0 with f999 better on >= 20 of 30 seeds AND a one-sided exact sign test (ties dropped) p < 0.05; AND "
        "non-inferiority on the other streams: mean event-F1(f999 - f995) >= -0.01 on Gaussian 'weekend' and on "
        "'weekend_t3'; AND f999's mean false-alarm rate on normal 'weekend_t5' test points is <= 0.0075."
    ),
    "H2_guardrail": "Under the forgetting H1 picks, robust_z mean F1 on 'weekend_t3' >= mean F1 on 'weekend' - 0.10.",
    "expectation": (
        "Written before the run, from dev seeds 153-155 (t5 better on 1 of 3, mean -0.086; Gaussian -0.049; t3 "
        "-0.077): H1 fails - slice 11's t5 gain was a 10-seed fluctuation - and H2 fails as in slices 6-11."
    ),
    "reported_not_decided": "event precision / recall per arm, thresholds and FARs; slice 11 + 12 pooled (40 seeds).",
}


def run_slice12_experiment(seed: int, scenario: str, n: int = 6000, windows=(0.3, 0.2, 0.5), rate: float = RATE,
                           tolerance: int = 20, n_events: int = 24) -> dict:
    stream = make_drifting_stream(n=n, n_events=n_events, warmup=600, min_gap=80, random_state=seed,
                                  **SCENARIOS6[scenario])
    fit, cal, test = contiguous_windows(n, windows)
    t, x, y = stream.frame["t"].to_numpy(), stream.values, stream.labels
    obs = stream.frame["observed"].to_numpy()
    keep_cal, normal_test = obs[cal] & (y[cal] == 0), obs[test] & (y[test] == 0)
    row = {"seed": int(seed), "scenario": scenario}
    for arm, f in ARMS.items():
        s = RobustZDetector(window=200, missing="skip").score(residuals5(x, t, fit, stream.meta["period"], "harm_dw3", f))
        c = s[cal][keep_cal]
        th = false_alarm_threshold(c[np.isfinite(c)], rate)
        m = _metrics(y[test], obs[test], (s[test] > th).astype(int), tolerance)
        row[f"{arm}_threshold"] = float(th)
        row[f"{arm}_f1"] = float(m["event_f1"])
        row[f"{arm}_precision"] = float(m["event_precision"])
        row[f"{arm}_recall"] = float(m["event_recall"])
        row[f"{arm}_far"] = float((s[test][normal_test] > th).mean())
    return row


def run_slice12_grid(seeds: Iterable[int] = EVAL_SEEDS, scenarios: Iterable[str] = tuple(SCENARIOS6)) -> pd.DataFrame:
    return pd.DataFrame([run_slice12_experiment(s, sc) for sc in scenarios for s in seeds])


def sign_test_p(diff: np.ndarray) -> float:
    """One-sided exact sign test that f999 beats f995 more often than not (ties dropped)."""
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    if wins + losses == 0:
        return 1.0
    return float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue)


def decide(df: pd.DataFrame) -> dict:
    d = df.set_index(["scenario", "seed"])
    t5, t3, g = d.loc["weekend_t5"], d.loc["weekend_t3"], d.loc["weekend"]
    d5 = (t5.f999_f1 - t5.f995_f1).to_numpy()
    d3 = (t3.f999_f1 - t3.f995_f1).to_numpy()
    dg = (g.f999_f1 - g.f995_f1).to_numpy()
    p = sign_test_p(d5)
    far = float(t5.f999_far.mean())
    h1 = bool(d5.mean() > 0 and int((d5 > 0).sum()) >= MIN_BETTER and p < ALPHA
              and dg.mean() >= -NONINF and d3.mean() >= -NONINF and far <= FAR_CAP)
    arm = "f999" if h1 else "f995"
    t3_f1, g_f1 = float(t3[f"{arm}_f1"].mean()), float(g[f"{arm}_f1"].mean())
    return {"H1": h1, "t5_f1_diff": float(d5.mean()), "t5_seeds_better": int((d5 > 0).sum()),
            "t5_seeds_worse": int((d5 < 0).sum()), "t5_sign_p": p, "t5_f999_far": far,
            "t5_f995_far": float(t5.f995_far.mean()), "gauss_f1_diff": float(dg.mean()),
            "t3_f1_diff": float(d3.mean()), "arm": arm, "t3_f1": t3_f1, "gauss_f1": g_f1,
            "guardrail_margin": t3_f1 - (g_f1 - 0.10), "H2": bool(t3_f1 >= g_f1 - 0.10)}


def posthoc_pooled(df11: pd.DataFrame, df12: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Post-hoc, decides nothing: slice 11 + slice 12 seeds pooled (40 per stream).

    Mean event-F1(f999 - f995) per scenario with a percentile bootstrap 95% CI over seeds, the
    seed win / loss counts, and (slice 12 seeds only, since slice 11 did not keep them) the
    precision and recall changes that make up the F1 change.
    """
    rng = np.random.default_rng(seed)
    pooled = pd.concat([df11.assign(slice=11), df12.assign(slice=12)], ignore_index=True)
    rows = []
    for sc, g in pooled.groupby("scenario", sort=True):
        d = (g.f999_f1 - g.f995_f1).to_numpy()
        boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        g12 = g[g["slice"] == 12]
        rows.append({"scenario": sc, "n_seeds": len(d), "f1_diff": float(d.mean()), "ci_lo": float(lo),
                     "ci_hi": float(hi), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                     "slice11_diff": float(d[(g["slice"] == 11).to_numpy()].mean()),
                     "slice12_diff": float(d[(g["slice"] == 12).to_numpy()].mean()),
                     "precision_diff_s12": float((g12.f999_precision - g12.f995_precision).mean()),
                     "recall_diff_s12": float((g12.f999_recall - g12.f995_recall).mean())})
    return pd.DataFrame(rows)
