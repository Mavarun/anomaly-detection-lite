"""Slice 13: a longer robust-scale window for robust_z under heavy-tailed noise.

Slices 6-12 all missed slice 6's heavy-tail guardrail (t(3) F1 >= Gaussian F1 - 0.10). Slice 12's post-hoc
reading ruled out the de-seasonaliser's memory and pointed at the residual's tails: the threshold's rank (slices
7-10, all OFF) or the robust scale. The scale has not been tested. robust_z divides by 1.4826 x MAD over a
trailing 200-point window; under t(3) noise a 200-point MAD is a noisy scale, and every dip in it inflates the
z-score of an ordinary point, so the 0.5% calibration quantile has to sit high and short events are missed.
A 600-point window cuts the MAD's sampling noise by about sqrt(3) at the cost of slower adaptation to scale
changes (the streams have a slow variance drift).

* Harness: slice 12's, unchanged (``harm_dw3`` residual, forgetting 0.995, calibration-window 0.5% quantile
  threshold, event tolerance 20, n = 6000, windows 0.3 / 0.2 / 0.5). Only ``RobustZDetector(window=...)`` changes;
  ``min_periods`` keeps the detector default (window // 4), so both arms are warm well before the calibration window.
* Seeds: evaluation 900-929 (30), fresh. Dev seeds 156-158 were run once to write the expectation:
  t3 F1 0.803 / 0.822 / 0.749 -> 0.868 / 0.748 / 0.716; Gaussian 0.840 / 0.833 / 0.871 -> 0.915 / 0.728 / 0.848;
  t5 0.886 / 0.819 / 0.745 -> 0.937 / 0.729 / 0.701.
* A default applies to every stream, so a t(3) win only ships if the Gaussian and t(5) streams are not hurt
  (non-inferiority margin 0.01 F1), with slice 12's sign-test bar.

:data:`PREREGISTERED` was committed before any evaluation seed ran.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from anomaly_lite.drift_eval import _metrics
from anomaly_lite.slice5_eval import residuals5
from anomaly_lite.slice6_eval import SCENARIOS6
from anomaly_lite.slice11_eval import FAR_CAP, RATE
from anomaly_lite.slice12_eval import sign_test_p
from anomaly_lite.stream_data import contiguous_windows, make_drifting_stream
from anomaly_lite.streaming import RobustZDetector
from anomaly_lite.thresholds import false_alarm_threshold

ARMS = {"w200": 200, "w600": 600}
FORGETTING = 0.995
EVAL_SEEDS = tuple(range(900, 930))
DEV_SEEDS = (156, 157, 158)
MIN_BETTER = 20
ALPHA = 0.05
NONINF = 0.01

PREREGISTERED = {
    "H1_t3_scale_window": (
        "robust_z's default trailing window switches 200 -> 600 iff, with the harm_dw3 residual (forgetting 0.995) and "
        "the calibration-window 0.5% quantile threshold over fresh seeds 900-929: on 'weekend_t3' mean "
        "event-F1(w600 - w200) > 0 with w600 better on >= 20 of 30 seeds AND a one-sided exact sign test (ties "
        "dropped) p < 0.05; AND non-inferiority on the other streams: mean event-F1(w600 - w200) >= -0.01 on Gaussian "
        "'weekend' and on 'weekend_t5'; AND w600's mean false-alarm rate on normal 'weekend_t3' test points is <= 0.0075."
    ),
    "H2_guardrail": "Under the window H1 picks, robust_z mean F1 on 'weekend_t3' >= mean F1 on 'weekend' - 0.10.",
    "expectation": (
        "Written before the run, from dev seeds 156-158 (t3 better on 1 of 3, mean -0.014; Gaussian -0.018; t5 "
        "-0.028): H1 fails - the longer window helps some seeds and hurts others about equally - and H2 fails as in "
        "slices 6-12."
    ),
    "reported_not_decided": "event precision / recall per arm, thresholds and FARs; the scale's own variability "
                            "(coefficient of variation of the robust scale on normal test points) per arm.",
}


def _scale(r: np.ndarray, window: int) -> np.ndarray:
    """The robust scale robust_z divides by at each step (same trailing window, current point excluded)."""
    past = pd.Series(r).shift(1).rolling(window, min_periods=max(3, window // 4))
    mad = past.apply(lambda w: np.nanmedian(np.abs(w - np.nanmedian(w))), raw=True)
    return (mad * 1.4826).to_numpy()


def run_slice13_experiment(seed: int, scenario: str, n: int = 6000, windows=(0.3, 0.2, 0.5), rate: float = RATE,
                           tolerance: int = 20, n_events: int = 24, with_scale: bool = False) -> dict:
    stream = make_drifting_stream(n=n, n_events=n_events, warmup=600, min_gap=80, random_state=seed,
                                  **SCENARIOS6[scenario])
    fit, cal, test = contiguous_windows(n, windows)
    t, x, y = stream.frame["t"].to_numpy(), stream.values, stream.labels
    obs = stream.frame["observed"].to_numpy()
    keep_cal, normal_test = obs[cal] & (y[cal] == 0), obs[test] & (y[test] == 0)
    r = residuals5(x, t, fit, stream.meta["period"], "harm_dw3", FORGETTING)
    row = {"seed": int(seed), "scenario": scenario}
    for arm, w in ARMS.items():
        s = RobustZDetector(window=w, missing="skip").score(r)
        c = s[cal][keep_cal]
        th = false_alarm_threshold(c[np.isfinite(c)], rate)
        m = _metrics(y[test], obs[test], (s[test] > th).astype(int), tolerance)
        row[f"{arm}_threshold"] = float(th)
        row[f"{arm}_f1"] = float(m["event_f1"])
        row[f"{arm}_precision"] = float(m["event_precision"])
        row[f"{arm}_recall"] = float(m["event_recall"])
        row[f"{arm}_far"] = float((s[test][normal_test] > th).mean())
        if with_scale:
            sc = _scale(r, w)[test][normal_test]
            sc = sc[np.isfinite(sc)]
            row[f"{arm}_scale_cv"] = float(sc.std() / sc.mean())
    return row


def run_slice13_grid(seeds: Iterable[int] = EVAL_SEEDS, scenarios: Iterable[str] = tuple(SCENARIOS6),
                     with_scale: bool = True) -> pd.DataFrame:
    return pd.DataFrame([run_slice13_experiment(s, sc, with_scale=with_scale) for sc in scenarios for s in seeds])


def decide(df: pd.DataFrame) -> dict:
    d = df.set_index(["scenario", "seed"])
    t3, t5, g = d.loc["weekend_t3"], d.loc["weekend_t5"], d.loc["weekend"]
    d3 = (t3.w600_f1 - t3.w200_f1).to_numpy()
    d5 = (t5.w600_f1 - t5.w200_f1).to_numpy()
    dg = (g.w600_f1 - g.w200_f1).to_numpy()
    p = sign_test_p(d3)
    far = float(t3.w600_far.mean())
    h1 = bool(d3.mean() > 0 and int((d3 > 0).sum()) >= MIN_BETTER and p < ALPHA
              and dg.mean() >= -NONINF and d5.mean() >= -NONINF and far <= FAR_CAP)
    arm = "w600" if h1 else "w200"
    t3_f1, g_f1 = float(t3[f"{arm}_f1"].mean()), float(g[f"{arm}_f1"].mean())
    return {"H1": h1, "t3_f1_diff": float(d3.mean()), "t3_seeds_better": int((d3 > 0).sum()),
            "t3_seeds_worse": int((d3 < 0).sum()), "t3_sign_p": p, "t3_w600_far": far,
            "t3_w200_far": float(t3.w200_far.mean()), "gauss_f1_diff": float(dg.mean()),
            "t5_f1_diff": float(d5.mean()), "arm": arm, "t3_f1": t3_f1, "gauss_f1": g_f1,
            "guardrail_margin": t3_f1 - (g_f1 - 0.10), "H2": bool(t3_f1 >= g_f1 - 0.10)}


def posthoc(df: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Post-hoc, decides nothing: per stream, mean event-F1(w600 - w200) with a percentile bootstrap 95% CI over
    the 30 seeds, the precision / recall / threshold / scale-noise changes behind it, and the guardrail margin each
    arm would give (slice 6's line: t3 F1 - (Gaussian F1 - 0.10); the same value on every row)."""
    rng = np.random.default_rng(seed)
    m = df.groupby("scenario")[["w200_f1", "w600_f1"]].mean()
    margins = {a: float(m.loc["weekend_t3", f"{a}_f1"] - (m.loc["weekend", f"{a}_f1"] - 0.10)) for a in ARMS}
    rows = []
    for sc, g in df.groupby("scenario", sort=True):
        d = (g.w600_f1 - g.w200_f1).to_numpy()
        boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"scenario": sc, "n_seeds": len(d), "f1_diff": float(d.mean()), "ci_lo": float(lo),
                     "ci_hi": float(hi), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                     "precision_diff": float((g.w600_precision - g.w200_precision).mean()),
                     "recall_diff": float((g.w600_recall - g.w200_recall).mean()),
                     "threshold_diff": float((g.w600_threshold - g.w200_threshold).mean()),
                     "scale_cv_w200": float(g.w200_scale_cv.mean()), "scale_cv_w600": float(g.w600_scale_cv.mean()),
                     "guardrail_margin_w200": margins["w200"], "guardrail_margin_w600": margins["w600"]})
    return pd.DataFrame(rows)
