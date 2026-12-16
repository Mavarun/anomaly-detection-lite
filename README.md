# anomaly-detection-lite

Research slices on anomaly detection with **honest evaluation**:

1. **Slice 1**: IsolationForest and OneClassSVM on synthetic contaminated Gaussian data, precision@k.
2. **Slice 2**: causal **streaming detectors** (EWMA, CUSUM, robust z), **point vs point-adjusted vs event-level** metrics, **threshold calibration on a held-out window**, an **IsolationForest vs LOF** benchmark on synthetic plus one public dataset, and a CUSUM check on the public **Nile** series.
3. **Slice 3**: the same stream under **slow drift and 5% missing data**; a causal **online de-seasonaliser**, an explicit **variance detector**, gap-skipping detectors, **walk-forward thresholds** (label-free rolling quantile and a rescaled held-out threshold) and an **alarm-cost model**, all scored out of sample with paired per-seed effects.
4. **Slice 4**: a **second (weekly) seasonality**, a causal **harmonic RLS de-seasonaliser**, a **freezable-reference CUSUM** and a **contamination-robust rolling threshold** (bulk-tail extrapolation), tested against the slice-3 baselines, with the CUSUM allowance re-examined.
5. **Slice 5**: a **non-sinusoidal weekend-dip** weekly shape, **per-period harmonic counts** and an **AR(1)-prewhitened CUSUM** that uses the textbook allowance, with decision rules **pre-registered** before the evaluation seeds were run. Weekly harmonics ship ON; the prewhitened CUSUM ships OFF.
6. **Slice 6 (this PR)**: **heavy-tailed (Student-t) noise** and a **clipped prewhitened CUSUM**, both rules pre-registered. The clip ships OFF, and the shipped robust z fails its heavy-tail guardrail (0.851 -> 0.731 F1 under t(3)).

**Not a production claim.** Reproducible, offline, seeded demos on planted anomalies plus two small public datasets bundled with scikit-learn / statsmodels.

## Stack

`numpy` · `pandas` · `scikit-learn` · `scipy` · `statsmodels` · `pytest`

## Install / run

```bash
pip install -e ".[dev]"
pytest -q
python scripts/run_anomaly_slice.py      # slice 1
python scripts/run_streaming_slice.py    # slice 2 (~16 s on CPU)
python scripts/run_drift_slice.py        # slice 3 (~30 s on CPU)
python scripts/run_slice4.py             # slice 4 (~2 min on CPU)
python scripts/run_slice5.py             # slice 5 (~20 s on CPU)
python scripts/run_slice6.py             # slice 6 (~10 s on CPU)
python scripts/run_slice9.py             # slice 9 pooled calibration (~10 s; --posthoc ~10 s)
python scripts/run_slice10.py            # slice 10 pooled after the weekly de-seasonaliser (~15 s)
python scripts/run_slice11.py            # slice 11 longer de-seasonaliser memory (~13 s)
python scripts/run_slice12.py            # slice 12 t(5) replication of slice 11, 30 fresh seeds (~35 s; --posthoc <1 s)
python scripts/run_slice13.py            # slice 13 robust_z scale window 200 vs 600, 30 fresh seeds (~80 s; --posthoc <1 s)
python scripts/run_slice14.py            # slice 14 scale window 200 vs 600, magnitude rule, 60 fresh seeds (~95 s; --posthoc <1 s)
```

CI: `.github/workflows/tests.yml` runs pytest on push / PR (Python 3.11 and 3.12).

---

## Slice 14 (scale window, magnitude rule): the 600-point window passes on 60 fresh seeds and becomes robust_z's default

Slice 13's weakness: the 600-point robust-scale window gave t(3) +0.025 event F1 with a paired CI clear of zero, but
its bar was a sign test over 30 seeds. It named the follow-up: a pre-registered magnitude rule or more seeds, on
seeds other than 900-929. Slice 14 does both and changes nothing else (slice 13's experiment function, the same arms,
margin and FAR cap). Fresh seeds 1000-1059; `src/anomaly_lite/slice14_eval.py`, `python scripts/run_slice14.py`
(~95 s).

The rules, committed and pushed before the run (`PREREGISTERED`):

- **H1:** on `weekend_t3`, mean F1(w600 - w200) > 0 and a one-sided paired t-test p < 0.05; Gaussian and t5
  non-inferior on the mean (>= -0.01); t3 FAR <= 0.0075. If it passes, robust_z's default window becomes 600.
- **H2:** slice 6's guardrail under the window H1 picks.
- **Expectation** (from slice 13's spent seeds): t3 passes, Gaussian fails narrowly, so H1 fails; H2 fails.

| scenario | event F1 w200 / w600 | seeds better / worse | precision | recall | test FAR | threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| weekend | 0.842 / 0.835 | 33 / 27 | 0.864 / 0.861 | 0.840 / 0.827 | 0.0056 / 0.0059 | 3.01 / 2.91 |
| weekend_t3 | 0.709 / 0.736 | 41 / 18 | 0.741 / 0.781 | 0.701 / 0.721 | 0.0057 / 0.0056 | 4.59 / 4.23 |
| weekend_t5 | 0.783 / 0.797 | 37 / 23 | 0.833 / 0.836 | 0.756 / 0.779 | 0.0044 / 0.0052 | 3.63 / 3.38 |

- **H1 passes, so robust_z's default window is now 600.** On t3 the mean gain is +0.027 (paired t-test p = 0.0017;
  slice 13's sign test would also pass, 41 of 60 seeds better, p = 0.0019). Gaussian -0.008 (inside the 0.01
  margin), t5 +0.014, t3 FAR 0.0056. Every earlier slice pins `window=200`, so their artifacts still reproduce.
- **H2 passes for the first time in slices 6-14,** by +0.0011 (w200: -0.034). See the post-hoc: the pass needs the
  Gaussian loss.
- The expectation was wrong on H1: the Gaussian mean stayed inside the margin.

### Post-hoc reading (decides nothing; `python scripts/run_slice14.py --posthoc`, `artifacts/slice14_posthoc.json`)

| seeds | scenario | F1 change w600 - w200 | bootstrap 95% CI | precision change | recall change |
| --- | --- | ---: | --- | ---: | ---: |
| 60 (1000-1059) | weekend | -0.008 | [-0.023, 0.007] | -0.003 | -0.012 |
| 60 (1000-1059) | weekend_t3 | +0.027 | [0.010, 0.044] | +0.040 | +0.020 |
| 60 (1000-1059) | weekend_t5 | +0.014 | [0.001, 0.028] | +0.004 | +0.023 |
| 90 (+ 900-929) | weekend | -0.008 | [-0.019, 0.003] | +0.007 | -0.022 |
| 90 (+ 900-929) | weekend_t3 | +0.026 | [0.012, 0.040] | +0.033 | +0.021 |
| 90 (+ 900-929) | weekend_t5 | +0.020 | [0.009, 0.032] | +0.021 | +0.016 |

- The heavy-tail gain replicates: the CIs clear zero on t3 and t5, on the 60 fresh seeds and on all 90.
- The Gaussian stream passes the pre-registered *mean* margin, but its CI reaches below -0.01 on both seed sets, so
  non-inferiority is not shown by the CI. The loss is recall.
- The guardrail margin moves from -0.034 to +0.0011 as the t3 gain (+0.027) plus the Gaussian loss (-0.008). With
  Gaussian F1 unchanged it would be -0.0066: the pass is partly the Gaussian stream getting worse, not only t3
  getting better.

### Assumptions and limits

- Synthetic weekly-dip streams only (Gaussian, t(5), t(3) noise with a slow variance drift); one residual
  (`harm_dw3`, forgetting 0.995) and the calibration-window 0.5% quantile threshold.
- The default changes for every stream, and the Gaussian stream pays about 0.008 F1 (recall) for the heavy-tail gain.
- One alternative window (600). 1000 or a scale floor were not tried.

### Weaknesses

- Gaussian non-inferiority rests on the point estimate; a CI-based margin would not have passed.
- The guardrail pass is +0.0011 and depends on the Gaussian loss, so it is not a fix of slice 6's heavy-tail gap.
- Next: a scale floor from the calibration window (named in slice 13) to win the Gaussian recall back, pre-registered
  with a CI-based non-inferiority bar on fresh seeds (not 900-929 or 1000-1059).

## Slice 13 (longer robust-scale window): a positive mean that misses the pre-registered bar, ships OFF

Slice 12's post-hoc reading pointed at the residual's tails, either the threshold's rank or the robust scale, as the
lever for heavy-tailed noise. Slices 7-10 tested the rank. Slice 13 tests the scale. robust_z divides by 1.4826 x
MAD over a trailing 200-point window. Under t(3) noise that scale is itself noisy, and every dip in it inflates an
ordinary point's z-score. A 600-point window should cut the MAD's noise by about sqrt(3), at the cost of slower
adaptation to the slow variance drift. The harness is slice 12's with only `RobustZDetector(window=...)` changed.
Fresh seeds 900-929; `src/anomaly_lite/slice13_eval.py`, `python scripts/run_slice13.py` (~80 s).

The rules, committed and pushed before the run (`PREREGISTERED`):

- **H1:** on `weekend_t3`, F1(w600 - w200) > 0 on average, better on >= 20/30 seeds, and a one-sided exact sign test
  p < 0.05. Gaussian and t5 must be non-inferior (>= -0.01), and the t3 FAR must stay <= 0.0075.
- **H2:** slice 6's guardrail under the window H1 picks.
- **Expectation** (dev seeds 156-158: t3 better on 1 of 3, mean -0.014): H1 fails; H2 fails.

| scenario | event F1 w200 / w600 | seeds better | precision | recall | test FAR | threshold | scale CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| weekend | 0.843 / 0.835 | 13/30 | 0.850 / 0.877 | 0.852 / 0.810 | 0.0062 / 0.0058 | 2.94 / 2.96 | 0.185 / 0.086 |
| weekend_t3 | 0.710 / 0.735 | 18/30 | 0.733 / 0.754 | 0.712 / 0.735 | 0.0056 / 0.0051 | 4.53 / 4.25 | 0.227 / 0.100 |
| weekend_t5 | 0.766 / 0.799 | 23/30 | 0.784 / 0.837 | 0.774 / 0.777 | 0.0056 / 0.0047 | 3.57 / 3.48 | 0.206 / 0.093 |

- **H1 fails, so robust_z keeps window 200.** On t3 the mean gain is +0.025, but w600 is better on only 18/30
  seeds (bar 20; sign test p = 0.181). Gaussian -0.009 (non-inferior), t5 +0.033, t3 FAR 0.0051.
- **H2 fails** with margin -0.033 at w200.
- The expectation held on both decisions, but its dev-seed sign was wrong. The mean effect is positive on both
  heavy-tailed streams, and three seeds could not show that.
- The scale's coefficient of variation on normal test points (reported, not decided) halves on every stream, as
  the sqrt(3) argument predicts.

### Post-hoc reading (decides nothing; `python scripts/run_slice13.py --posthoc`, `artifacts/slice13_posthoc.csv`)

| scenario | F1 change w600 - w200 | bootstrap 95% CI | precision change | recall change | threshold change |
| --- | ---: | --- | ---: | ---: | ---: |
| weekend | -0.009 | [-0.027, 0.010] | +0.027 | -0.042 | +0.01 |
| weekend_t3 | +0.025 | [0.001, 0.048] | +0.020 | +0.023 | -0.28 |
| weekend_t5 | +0.033 | [0.015, 0.052] | +0.054 | +0.003 | -0.09 |

- The paired CIs exclude zero on both heavy-tailed streams. The sign-test bar measures how often w600 wins, not
  by how much, and on t3 the wins are larger than the losses. This is the first residual-tail lever in slices 6-13
  with a CI clear of zero on t3. It is still not a pass: the decision rule was the sign test.
- On t3 both precision and recall rise, and the 0.5% threshold drops by 0.28: a steadier scale lets the
  calibration quantile sit lower. On Gaussian noise the longer window trades recall for precision.
- Under w600, slice 6's guardrail line would be met by +0.00004. That is only because Gaussian F1 falls while t3
  rises, so it is a coincidence of two moves, not a fix.

### Weaknesses

- One alternative value (600) and one stream family. The post-hoc CI suggests a real but small t3 effect, which a
  sign test over 30 seeds cannot confirm at this size. A follow-up would need its own pre-registered test, either on
  a magnitude rule (paired CI or t-test) or with more seeds, plus a fix for the Gaussian recall loss (for example a
  scale floor from the calibration window). It should not reuse seeds 900-929. (Slice 14, above: the magnitude rule on 60 fresh seeds
  passes and 600 becomes the default.)
- The scale CV is measured on normal test points only. How fast each window tracks the slow variance drift is not
  measured separately.

## Slice 12 (t(5) replication of the longer memory): the gain does not replicate, ships OFF

Slice 11 decided `forgetting = 0.999` on t(3) noise only (OFF) and reported, without deciding, a t(5) gain of +0.031
event F1 on 8/10 seeds. Its weakness section said that needed its own pre-registered test on fresh seeds; slice 12
is that test, with three times the seeds (800-829) and slice 11's harness unchanged (each row now also keeps event
precision and recall). `src/anomaly_lite/slice12_eval.py`, `python scripts/run_slice12.py` (~35 s).

The rules, committed before the run (`PREREGISTERED`):

- **H1:** on `weekend_t5`, F1(0.999 - 0.995) > 0 on average, better on >= 20/30 seeds, and a one-sided exact sign
  test p < 0.05. A default applies to every stream, so Gaussian and t3 must both be non-inferior (mean F1 change
  >= -0.01), and the t5 FAR must stay <= 0.0075.
- **H2:** slice 6's guardrail under the forgetting H1 picks.
- **Expectation** (dev seeds 153-155: t5 better on 1 of 3, mean -0.086): H1 fails; H2 fails.

| scenario | event F1 0.995 / 0.999 | seeds better | precision | recall | test FAR | threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| weekend | 0.843 / 0.845 | 18/30 | 0.863 / 0.869 | 0.842 / 0.843 | 0.0057 / 0.0051 | 2.99 / 2.99 |
| weekend_t3 | 0.705 / 0.694 | 13/30 | 0.743 / 0.718 | 0.698 / 0.701 | 0.0057 / 0.0064 | 4.47 / 4.18 |
| weekend_t5 | 0.791 / 0.798 | 19/30 | 0.844 / 0.832 | 0.762 / 0.789 | 0.0044 / 0.0050 | 3.65 / 3.50 |

- **H1 fails, so forgetting stays 0.995.** The t5 gain shrinks from slice 11's +0.031 to +0.007. It is better on
  19/30 seeds (one short of the bar; sign test p = 0.100). The t3 non-inferiority part fails on its own as well
  (-0.011). Gaussian +0.002; t5 FAR 0.0050, inside the cap.
- **H2 fails** with margin -0.037 at 0.995. Slices 6-12 have now all missed this line.
- The expectation held on both. Its dev-seed size (-0.086) was far too pessimistic: three seeds give the sign
  at best.

### Post-hoc reading (decides nothing; `python scripts/run_slice12.py --posthoc`, `artifacts/slice12_posthoc_pooled.csv`)

| scenario | slice 11 + 12 seeds | F1 change 0.999 - 0.995 | bootstrap 95% CI | better / worse |
| --- | ---: | ---: | --- | ---: |
| weekend | 40 | +0.002 | [-0.009, 0.013] | 23 / 16 |
| weekend_t3 | 40 | -0.006 | [-0.028, 0.016] | 17 / 22 |
| weekend_t5 | 40 | +0.013 | [-0.007, 0.033] | 27 / 13 |

- Pooled over 40 seeds, every CI straddles zero. The longer memory has no detectable effect on any stream.
- On slice 12's t5 seeds the F1 change is recall (+0.027) bought with precision (-0.012). The threshold drops
  (3.65 → 3.50), so the longer memory lets more points through rather than producing a cleaner residual.
- So the de-seasonaliser's memory is not the lever for heavy tails. Slices 6-12 point at the residual's tails
  themselves (the threshold's rank, the robust scale) rather than its weekly shape.

### Weaknesses

- One stream family and one alternative value (0.999); a value between (e.g. 0.998) is not tested and, given the
  pooled CIs, is unlikely to be worth a slice of its own. (Slice 13 moved to the robust scale instead.)
- The sign test ignores effect size. A one-sided paired t-test on the same 30 t5 seeds reads the same (p = 0.30;
  mean +0.007 against a per-seed sd of 0.070), but it was not the pre-registered rule.

## Slice 11 (longer memory for the weekly de-seasonaliser): one seed carries the gain, ships OFF

The weekly de-seasonaliser updates by recursive least squares with `forgetting = 0.995`, a memory of about 200
steps, while the weekly cycle it tracks is 672 steps. Slice 11 asks whether `0.999` (about 1,000 steps) is a cheaper
fix for heavy-tailed noise than slices 9-10's threshold rules. Only the residual changes; robust_z and the shipped
calibration-window threshold stay. Fresh seeds 700-709; `src/anomaly_lite/slice11_eval.py`,
`python scripts/run_slice11.py` (~13 s).

The rules, committed before the run:

- **H1:** on `weekend_t3`, F1(0.999 - 0.995) > 0 on average and better on >= 7/10 seeds; Gaussian F1 >= -0.01;
  t3 FAR <= 0.0075 (slice 9's bar).
- **H2:** slice 6's guardrail under the forgetting H1 picks.
- **Expectation** (dev seeds 150-152: t3 better on 2 of 3, Gaussian -0.006): H1 fails on the 7-of-10 part; H2 fails.

| scenario | event F1 0.995 / 0.999 | seeds better | test FAR 0.995 / 0.999 | threshold 0.995 / 0.999 |
| --- | ---: | ---: | ---: | ---: |
| weekend | 0.840 / 0.844 | 5/10 | 0.0053 / 0.0045 | 3.02 / 3.02 |
| weekend_t3 | 0.683 / 0.690 | 4/10 | 0.0051 / 0.0054 | 5.12 / 4.97 |
| weekend_t5 | 0.786 / 0.817 | 8/10 | 0.0059 / 0.0046 | 3.56 / 3.48 |

- **H1 fails, so forgetting stays 0.995.** The t3 mean gain (+0.007) comes from one seed (705: +0.131). The other
  nine are 4 worse, 1 tied and 4 better. Gaussian +0.003; t3 FAR 0.0054, inside the cap.
- **H2 fails** with margin -0.058 at 0.995. On slice 10's seeds the same rule missed by 0.002, so the guardrail
  line moves by about 0.05 between seed blocks. Ten seeds cannot tell a 0.002 miss from a pass.
- t(5) gains +0.031 on 8/10 seeds. It was reported, not decided, so it changes nothing here.
- The expectation held.

### Weaknesses

- Ten seeds, one stream family, one alternative value. The t(5) result suggests a moderate-tail benefit, but it
  would need its own pre-registered test on fresh seeds.

## Slice 10 (pooled after the weekly de-seasonaliser): the cause is found, the rule still ships OFF

Slice 9's post-hoc reading found fit-window normal scores far wider than held-out ones and left the cause open.
**The cause is in the residuals, not the detectors' warm-up:** with `harm_dw3`, `residuals5` keeps the slice-4
daily-only static residual on the fit window and applies the weekly harmonic profile only after it. The fit-window
residual still holds the weekend dip, so slice 9 pooled two different residual series. (On dev seeds 150-152 the
robust_z exceedances cycle with the 672-bar week rather than crowding the head.) `pooled_weekly`
(`src/anomaly_lite/slice10_eval.py`) re-scores the fit window with the weekly profile run in-sample, drops the first
200 points (robust_z's window), and pools those normal scores with the calibration window. Cal and test scores are
unchanged. Fresh seeds 600-609; run `python scripts/run_slice10.py` (~15 s).

The rules, committed before the run:

- **C0 (mechanism, decides nothing):** robust_z's fit-window exceed rate is <= 0.01 on `weekend` and `weekend_t3`.
- **H1:** slice 9's bar, unchanged (t3 F1 better on average and on >= 7/10 seeds; Gaussian F1 >= -0.01; t3 FAR <= 0.0075).
- **H2:** slice 6's guardrail under the rule H1 picks.
- **Expectation:** C0 holds; H1 fails on the 7-of-10 t3 part while the Gaussian part passes; H2 fails.

| scenario | detector | fit-window exceed rate | event F1 quantile / pooled_weekly | threshold quantile / pooled_weekly | test FAR quantile / pooled_weekly |
| --- | --- | ---: | ---: | ---: | ---: |
| weekend | robust_z | 0.0093 | 0.803 / 0.819 | 3.03 / 2.99 | 0.0068 / 0.0045 |
| weekend | cusum_k15 | 0.0505 | 0.592 / 0.305 | 5.96 / 12.03 | 0.0052 / 0.0017 |
| weekend | cusum_pw | 0.0420 | 0.721 / 0.385 | 5.78 / 10.33 | 0.0044 / 0.0002 |
| weekend_t3 | robust_z | 0.0048 | 0.701 / 0.692 | 4.90 / 4.60 | 0.0047 / 0.0049 |
| weekend_t3 | cusum_k15 | 0.0429 | 0.392 / 0.076 | 17.59 / 31.63 | 0.0068 / 0.0026 |
| weekend_t3 | cusum_pw | 0.0903 | 0.551 / 0.155 | 10.51 / 23.72 | 0.0154 / 0.0032 |
| weekend_t5 | robust_z | 0.0080 | 0.798 / 0.796 | 3.47 / 3.58 | 0.0051 / 0.0040 |
| weekend_t5 | cusum_k15 | 0.0397 | 0.500 / 0.224 | 7.90 / 18.22 | 0.0067 / 0.0024 |
| weekend_t5 | cusum_pw | 0.0734 | 0.669 / 0.196 | 7.22 / 17.13 | 0.0068 / 0.0004 |

- **C0 holds:** robust_z's fit-window exceed rate falls to 0.0093 (Gaussian) and 0.0048 (t3), against
  0.066 and 0.035 in slice 9. With the same residual, the fit window behaves like held-out data.
- **H1 fails, so `pooled_weekly` ships OFF.** On t3, F1 changes by -0.010 and is better on only
  4/10 seeds. On Gaussian streams it gains +0.015 (7/10), and the t3 FAR stays inside the cap
  (0.0049). More points under the rank do not lift t3 F1; the threshold barely moves (4.90 -> 4.60).
- **H2 fails** under the shipped rule: t3 F1 0.701 against a line of 0.703 (margin -0.002),
  the closest of slices 6-10.
- **The CUSUMs stay wide** (fit-window exceed rates 4-9%), so pooling doubles their thresholds and cuts their F1.
  Their accumulated state, not the residual, is what differs in the fit window.
- The expectation held.

### Weaknesses

- Ten seeds, one stream family. The weekly profile is run in-sample on the fit window, so its residual there is
  slightly tighter than out of sample; C0 shows it is close, not identical.

## Slice 9 (pooled calibration): more points under the 0.5% rank - ships OFF

Slice 6 traced part of the t(3) loss to the static threshold: the 0.5% rank of the 1,200-point calibration window
rests on about 6 points. Slice 9 tests the simplest way to put more points under that rank. `pooled` calibrates on
the normal points of the fit window (1,800) plus the calibration window (1,200), about 15 points under the rank.
It is compared with the shipped `quantile` rule on the slice 8 streams (`SCENARIOS6`, `harm_dw3`), using fresh
seeds 500-509 (`src/anomaly_lite/slice9_eval.py`). Run `python scripts/run_slice9.py` (~10 s) and `--posthoc`.

The rules, committed before the run:

- **H1:** robust_z switches to `pooled` only if three things hold. On weekend_t3, F1 must improve on average and on
  >= 7 of 10 seeds. Gaussian F1 must drop by no more than 0.01. The realised t3 test FAR must be <= 0.0075 (1.5x
  the budget).
- **H2:** slice 6's guardrail (t3 F1 >= Gaussian F1 - 0.10) holds under the rule H1 picks.
- **Expectation:** H1 fails on the FAR cap, because in-sample fit-window scores are too tight and pull the
  threshold down.

| scenario | detector | event F1 quantile / pooled | threshold quantile / pooled | test FAR quantile / pooled |
| --- | --- | ---: | ---: | ---: |
| weekend | cusum_k15 | 0.672 / 0.000 | 5.32 / 197.08 | 0.0105 / 0.0000 |
| weekend | cusum_pw | 0.787 / 0.442 | 5.58 / 11.25 | 0.0073 / 0.0013 |
| weekend | robust_z | 0.831 / 0.718 | 3.02 / 4.78 | 0.0067 / 0.0001 |
| weekend_t3 | cusum_k15 | 0.489 / 0.000 | 9.04 / 284.23 | 0.0146 / 0.0000 |
| weekend_t3 | cusum_pw | 0.625 / 0.165 | 9.93 / 38.24 | 0.0113 / 0.0024 |
| weekend_t3 | robust_z | 0.713 / 0.660 | 4.74 / 6.03 | 0.0045 / 0.0017 |
| weekend_t5 | cusum_k15 | 0.553 / 0.000 | 8.06 / 222.48 | 0.0093 / 0.0000 |
| weekend_t5 | cusum_pw | 0.695 / 0.214 | 7.40 / 25.09 | 0.0090 / 0.0008 |
| weekend_t5 | robust_z | 0.812 / 0.693 | 3.74 / 5.23 | 0.0033 / 0.0004 |

- **H1 fails, so `pooled` ships OFF.** On t3, F1 changes by -0.053, with pooled better on
  3/10 seeds. On Gaussian streams it changes by -0.113. The FAR cap was not
  what failed: pooled FAR is 0.0017.
- **The expectation was wrong in sign.** Pooling *raises* every mean threshold, so FAR and F1 both fall.
- **H2 fails** under the shipped rule on these seeds: t3 F1 0.713 against a line of
  0.731 (margin -0.018). That matches slices 6 and 7.

### Post-hoc reading (decides nothing)

The share of fit-window normal scores above the held-out calibration threshold should be about 0.005 if the two
windows behaved alike. The head share is the fraction of those exceedances in the first 600 points of the fit
window; spread evenly it would be 0.33.

| scenario | detector | fit-window exceed rate | head share |
| --- | --- | ---: | ---: |
| weekend | cusum_k15 | 0.316 | 0.22 |
| weekend | cusum_pw | 0.083 | 0.29 |
| weekend | robust_z | 0.066 | 0.44 |
| weekend_t3 | cusum_k15 | 0.358 | 0.21 |
| weekend_t3 | cusum_pw | 0.183 | 0.27 |
| weekend_t3 | robust_z | 0.035 | 0.42 |

Fit-window scores are far *wider* than held-out ones, not tighter. For robust_z the exceedances crowd the start of
the fit window. The fit window is not a stationary sample of the score. Detector warm-up and the CUSUMs'
accumulated state are candidate causes, but this slice does not isolate either. Any future pooling would have to
drop at least the head of the window, and that needs its own protocol.

### Weaknesses

- Ten seeds, one stream family, one de-seasonaliser. The cause of the wide fit-window scores is not isolated.

## Slice 8 (oracle ceiling): can any static threshold pass the heavy-tail guardrail?

Slices 6 and 7 both failed the guardrail (robust_z F1 under t(3) noise ≥ Gaussian F1 − 0.10). **Correction to
slice 7:** its post-hoc reading named a rank or log transform of the score as the next thing to try. With a static
threshold, that cannot help: a monotone transform flags exactly the same points (`tests/test_slice8_protocol.py`).
The question worth asking first is whether *any* static threshold reaches the guardrail. `oracle_threshold`
(`slice8_eval.py`) picks, per seed, the test-window quantile (65-point grid, 0.90-0.9995) that maximises event F1,
using the labels. That makes it an upper bound, not a method. Fresh seeds 400-409; run with
`python scripts/run_slice8.py` (~40 s) and `--posthoc`.

The rules, committed before the run:

- **H1:** the t3 oracle's mean F1 is ≥ Gaussian static F1 − 0.10. If not, no static threshold can pass the guardrail.
- **H2:** threshold choice counts as exhausted if the upper end of the oracle's t3 gain CI is below 0.05.

| scenario | detector | static F1 | oracle F1 | oracle F1 within 0.5% FAR (post-hoc) | threshold static / oracle | FAR static / oracle (post-hoc) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| weekend | robust_z | 0.841 | 0.872 | 0.851 | 2.89 / 3.20 | 0.0056 / 0.0028 |
| weekend | cusum_k15 | 0.638 | 0.887 | 0.645 | 5.30 / 0.95 | 0.0094 / 0.0237 |
| weekend | cusum_pw | 0.749 | 0.904 | 0.781 | 5.40 / 3.32 | 0.0054 / 0.0140 |
| weekend_t5 | robust_z | 0.791 | 0.835 | 0.800 | 3.36 / 3.40 | 0.0054 / 0.0057 |
| weekend_t5 | cusum_k15 | 0.519 | 0.850 | 0.569 | 6.99 / 1.59 | 0.0058 / 0.0246 |
| weekend_t5 | cusum_pw | 0.712 | 0.861 | 0.694 | 6.93 / 4.65 | 0.0072 / 0.0173 |
| weekend_t3 | robust_z | 0.718 | 0.795 | 0.761 | 4.53 / 3.56 | 0.0051 / 0.0122 |
| weekend_t3 | cusum_k15 | 0.411 | 0.809 | 0.492 | 12.76 / 2.65 | 0.0070 / 0.0318 |
| weekend_t3 | cusum_pw | 0.476 | 0.825 | 0.631 | 14.11 / 5.88 | 0.0043 / 0.0226 |

- **H1 passes:** the robust_z t3 oracle reaches 0.795, above the line of 0.741
  (0.841 − 0.10). The shipped static rule gets 0.718.
- **H2: not exhausted.** The oracle gain is +0.077 [0.050, 0.104],
  so a better static rule has room.

### Post-hoc reading (decides nothing)

- **The unconstrained oracle cheats on false alarms.** On t3 it runs at 1.22% FAR, about
  2.4x the 0.5% budget. Restricted to thresholds within the budget, the best t3 F1 is
  0.761. That still clears 0.741, but only by 0.019. So the
  guardrail is reachable inside the budget, but with a narrow margin. The calibrated rule leaves about
  0.043 on the table, and finding it needs labels the deployed rule does not have.
- **The CUSUMs are where static calibration fails badly.** Their t3 static thresholds sit 2-5x above the oracle's
  (cusum_pw 14.1 vs 5.9). Even within the FAR budget, their F1 could rise from 0.41-0.48 to 0.49-0.63. The CUSUM
  score's calibration-window tail under t(3) is the weak point, more than robust_z's.

### Weaknesses

- The oracle and budget oracle both choose on the test labels. They bound what thresholding can do; they are not
  rules. The grid has 65 quantiles, so a finer grid could be slightly higher.
- Ten seeds, one stream family, one de-seasonaliser.

## Slice 7 (peaks-over-threshold static threshold): pre-registered, ships OFF

Slice 6 blamed part of the t(3) loss on the static threshold: the empirical 0.5% rank of a
1,200-point calibration window rests on about 6 points. Slice 7 adds `gpd_tail_threshold`
(`thresholds.py`). It fits a generalized Pareto to the top 10% of normal calibration scores,
clips the shape to [-0.5, 0.5] and extrapolates to the 0.5% rate. `static_gpd` is compared with
`static_quantile` on the same streams (`harm_dw3`, `SCENARIOS6`) using fresh evaluation seeds
300-309 (`src/anomaly_lite/slice7_eval.py`, `python scripts/run_slice7.py`, ~10 s).

The rules, committed before the run:

- **H1:** the robust_z threshold switches to GPD only if, on weekend_t3, F1 improves on average
  and on ≥ 7 of 10 seeds, Gaussian F1 drops by no more than 0.01, and t3 cost/1k does not rise.
- **H2:** slice 6's guardrail, t3 F1 ≥ Gaussian F1 − 0.10, holds under the rule that H1 picks.

### Results (seeds 300-309; quantile / gpd; paired diff is gpd − quantile with bootstrap 95% CI)

| scenario | detector | event F1 | F1 diff [95% CI] | seeds gpd better | cost/1k | threshold | realised FAR |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: |
| weekend | robust_z | 0.855 / 0.858 | +0.003 [-0.003, +0.009] | 3/10 | 11.0 / 10.8 | 3.03 / 2.95 | 0.0056 / 0.0060 |
| weekend | cusum_k15 | 0.479 / 0.463 | -0.016 [-0.049, +0.010] | 1/10 | 29.6 / 29.9 | 8.60 / 8.11 | 0.0064 / 0.0067 |
| weekend | cusum_pw | 0.755 / 0.775 | +0.020 [+0.000, +0.043] | 3/10 | 18.4 / 17.0 | 6.23 / 5.81 | 0.0034 / 0.0050 |
| weekend_t5 | robust_z | 0.809 / 0.811 | +0.001 [-0.007, +0.013] | 5/10 | 13.4 / 13.1 | 3.40 / 3.31 | 0.0064 / 0.0075 |
| weekend_t5 | cusum_k15 | 0.566 / 0.606 | +0.040 [-0.030, +0.132] | 3/10 | 26.5 / 25.3 | 7.35 / 6.22 | 0.0129 / 0.0126 |
| weekend_t5 | cusum_pw | 0.760 / 0.786 | +0.026 [+0.000, +0.060] | 4/10 | 18.0 / 16.8 | 6.64 / 6.34 | 0.0067 / 0.0080 |
| weekend_t3 | robust_z | 0.752 / 0.763 | +0.011 [-0.013, +0.045] | 2/10 | 16.7 / 15.8 | 4.66 / 4.21 | 0.0044 / 0.0058 |
| weekend_t3 | cusum_k15 | 0.491 / 0.499 | +0.008 [-0.023, +0.043] | 3/10 | 29.5 / 29.4 | 11.73 / 10.56 | 0.0113 / 0.0111 |
| weekend_t3 | cusum_pw | 0.709 / 0.710 | +0.001 [-0.047, +0.036] | 5/10 | 21.1 / 20.9 | 9.00 / 8.73 | 0.0099 / 0.0109 |

- **H1 fails, so GPD ships OFF and `static_quantile` stays.** On weekend_t3, robust_z F1 rises
  by +0.011, but GPD is better on only 2/10 seeds. One seed
  carries the mean: on seed 308 the empirical rank jumped to 6.02 and F1 fell to 0.504. Without
  seed 308, robust_z t3 F1 is 0.779 (quantile)
  vs 0.774 (gpd). The Gaussian and cost parts pass.
- **H2 fails again:** robust_z F1 is 0.855 on Gaussian vs 0.752 on t3
  (-0.103, budget 0.10).

### Post-hoc reading (written after the decisions; `python scripts/run_slice7.py --posthoc`)

- **GPD does make the threshold steadier.** Across t3 seeds, the robust_z threshold's spread
  falls from 0.77 to
  0.49. GPD's realised FAR
  (0.0058) is closer to the 0.005 target than
  the empirical rank's (0.0044), which runs
  conservative.
- **Being closer to the target does not raise F1.** The lower threshold trades precision
  (0.809 → 0.776)
  for recall (0.732 → 0.770)
  at about the same F1.
- **Noise in the threshold estimate is not what drives the guardrail failure.** Even GPD's mean
  t3 threshold (4.21) is far above its
  Gaussian one (2.95). The true 0.5% quantile
  of t(3) residuals really is higher, so the same injected magnitudes clear it less often. A
  better tail estimate cannot close that gap. A score that stays roughly Gaussian under heavy
  tails (e.g. a rank or log transform) is the next thing to try. It is not tried here.
- cusum_pw's mean F1 is a little higher under GPD in every scenario (+0.001 to +0.026, gpd better on only 3-5/10 seeds, the rest mostly ties), but slice 7 made no
  decision about it, so it stays on the empirical rank.

## Slice 6 (heavy-tailed noise): hypotheses (pre-registered)

Slice 5 said every stream so far had Gaussian innovations. This slice keeps the slice-5 `weekend` stream and only swaps the innovation law for a unit-variance Student-t (`make_labelled_stream(noise_df=...)`): same marginal sd, AR(1) coefficient, events and labels, so any loss comes from the tails. The rules below are in `slice6_eval.PREREGISTERED` and were committed before evaluation seeds 0-9 were run on any heavy-tailed stream.

1. **H1 (clipped prewhitened CUSUM).** `PrewhitenedCUSUM(clip=3.0)` (`cusum_pwc`, each standardised innovation capped at ±3 before the sums) becomes the recommended setting iff, on harm_dw3 with the static threshold, its mean event F1 beats `clip=None` on `weekend_t3` with >= 7/10 seeds better, loses no more than 0.01 on Gaussian `weekend`, and its cost per 1k on `weekend_t3` is no higher.
2. **H2 (guardrail on what ships).** The shipped robust z + harm_dw3 loses no more than 0.10 event F1 going from Gaussian `weekend` to `weekend_t3`. A failure ships nothing and is reported as a weakness.

## Slice 6 results (`python scripts/run_slice6.py`, ~10 s; `artifacts/slice6_report.md`)

### Event F1 (mean ± std) and cost per 1k, harm_dw3, static threshold, 10 seeds

| scenario | robust_z | cusum_k15 | cusum_pw | cusum_pwc |
| --- | ---: | ---: | ---: | ---: |
| weekend (Gaussian) | 0.851 ± 0.077 / 11.1 | 0.709 ± 0.140 / 22.0 | 0.759 ± 0.051 / 18.5 | 0.802 ± 0.075 / 16.2 |
| weekend_t5 | 0.821 ± 0.059 / 12.7 | 0.607 ± 0.288 / 24.2 | 0.760 ± 0.049 / 18.4 | 0.692 ± 0.105 / 22.4 |
| weekend_t3 | 0.731 ± 0.179 / 18.2 | 0.368 ± 0.292 / 34.7 | 0.694 ± 0.229 / 21.3 | 0.578 ± 0.156 / 28.5 |

The Gaussian row reproduces the slice-5 harm_dw3 numbers exactly (a test checks this).

### Paired effect of the clip (cusum_pwc - cusum_pw), 10 seeds

| scenario | event F1 diff | 95% CI | seeds better | cost/1k diff |
| --- | ---: | :---: | ---: | ---: |
| weekend | +0.043 | [+0.017, +0.070] | 6/10 | -2.2 |
| weekend_t5 | -0.068 | [-0.111, -0.023] | 2/10 | +4.0 |
| weekend_t3 | -0.116 | [-0.219, +0.006] | 2/10 | +7.1 |

### Decisions

- **H1 fails, the clip ships OFF** (`clip=None` stays the default). It helps only on Gaussian noise, the case it was not built for, and hurts under both heavy-tailed laws.
- **H2 fails.** Robust z drops from 0.851 to 0.731 under t(3) (-0.120, budget 0.10). Nothing changes in what ships; this is now the main known weakness of the recommended detector.

### Post-hoc reading (decides nothing; `artifacts/slice6_posthoc.csv`)

- Tail draws in the calibration window push every static threshold up: robust z 2.89 -> 4.52, `cusum_pwc` 3.40 -> 5.81, `cusum_k15` 5.15 -> 12.33.
- The clip fails for a mechanical reason: it caps a spike's push at c - k = 2.5 per step, which is under the t(3) threshold, so `cusum_pwc` spike recall falls from 0.543 to 0.117. Bounding single draws only helps if the threshold does not move as well.
- Robust z mostly loses level shifts (recall 0.525 -> 0.322) and some spikes (1.000 -> 0.877).

### Weaknesses (slice 6)

- One heavy-tailed law (scaled Student-t) and one clip value, fixed in advance. No clip was tuned, and a clip tied to the threshold, or a heavy-tail-aware threshold (for example fitting the calibration tail with a t or GPD), was not tried.
- The calibration window is 20% of 6000 points, so at a 0.5% target rate the threshold rests on about 6 tail points. That is a big part of why t(3) moves it so much.
- Results are on 10 seeds with seed-level std of 0.15-0.29 for the CUSUMs under t(3); the clip's t(3) CI touches zero.
- Still synthetic: same AR(1) simulator, no real heavy-tailed data.

---

## Slice 5 hypotheses (pre-registered)

Slice 4 left two open weaknesses: its weekly cycle was an exact sinusoid, and the working CUSUM needed an allowance (k = 1.5) tuned on development seeds to this simulator's AR(1) noise. The decision rules below are in `slice5_eval.PREREGISTERED` and were committed before evaluation seeds 0-9 were run. Nothing was tuned; development seeds 100-105 were used only for smoke tests.

1. **H1 (weekly harmonics).** A non-sinusoidal weekly shape (a weekend dip) leaks past one weekly harmonic. Three weekly harmonics (`harm_dw3`, `n_harmonics=(1, 3)`) become the recommended profile iff robust-z event F1 improves on `weekend` on >= 7/10 seeds with a positive mean, and drops by no more than 0.01 on the sinusoidal `weekly` stream.
2. **H2 (prewhitened CUSUM).** Removing the AR(1) dependence (`PrewhitenedCUSUM`: phi and innovation scale estimated robustly on the reference window) lets the textbook k = 0.5 work without tuning. It replaces `cusum_k15` iff, on the recommended profile with the static threshold, its mean F1 is >= that of `cusum_k15` on both `weekly` and `weekend`, it wins on >= 6/10 seeds in at least one, and its cost per 1k is within 5% on both.

## Slice 5 method

- **Stream**: slice-4 `weekly` (drift plus a 672-step sinusoid, amplitude 1.5); `weekend` = the same drift plus `weekend_shape` (flat weekdays, two dipped weekend days, quarter-day ramps, zero mean, same peak-to-peak range as the sinusoid; `season2_shape="weekend"`); `weekend_missing` adds 5% missing in gaps. Same events and labels; the default `season2_shape="sine"` reproduces the slice-4 stream exactly.
- **De-seasonalisers**: `harm_dw` (slice 4, one harmonic each for 96 and 672) and `harm_dw3` (one daily, three weekly harmonics; `OnlineHarmonicProfile` now takes one harmonic count per period). Both are fitted on the fit window, then causal RLS with forgetting 0.995.
- **Detectors**: robust z, EWMA, raw CUSUM at k = 0.5 and k = 1.5, and `cusum_pw` = `PrewhitenedCUSUM` at k = 0.5. For phi = 0.6 a 2-sd level step becomes a 1-sd innovation step, for which k = 0.5 is the classical allowance. Gaps are bridged with a phi^g prediction.
- **Thresholds**: the static held-out FAR quantile (decides H1/H2) and the slice-4 bulk-tail rolling threshold (context only), target FAR 0.5%. Windows, tolerance (20), cost model and paired statistics (bootstrap 95% CI, exact sign test) as in slices 3-4. 10 evaluation seeds, test window only.

## Slice 5 results

### Event F1 (mean ± std) and cost per 1k, static FAR-quantile threshold, test window, 10 seeds

| scenario | detector | harm_dw F1 | harm_dw3 F1 | harm_dw cost/1k | harm_dw3 cost/1k | harm_dw3 delay |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| weekly | robust_z | 0.897 ± 0.023 | 0.905 ± 0.036 | 7.9 | 7.9 | 4.5 |
| weekly | ewma | 0.809 ± 0.039 | 0.791 ± 0.056 | 8.4 | 9.4 | 4.1 |
| weekly | cusum | 0.108 ± 0.197 | 0.075 ± 0.169 | 41.9 | 42.5 | 25.6 |
| weekly | cusum_k15 | 0.790 ± 0.147 | 0.805 ± 0.133 | 15.8 | 15.5 | 6.6 |
| weekly | cusum_pw | 0.764 ± 0.047 | 0.771 ± 0.055 | 18.0 | 17.7 | 4.8 |
| weekend | robust_z | 0.738 ± 0.079 | 0.851 ± 0.077 | 18.7 | 11.1 | 3.3 |
| weekend | ewma | 0.778 ± 0.068 | 0.772 ± 0.084 | 10.3 | 10.8 | 4.7 |
| weekend | cusum | 0.132 ± 0.174 | 0.027 ± 0.084 | 41.7 | 43.4 | 16.5 |
| weekend | cusum_k15 | 0.450 ± 0.169 | 0.709 ± 0.140 | 33.0 | 22.0 | 13.9 |
| weekend | cusum_pw | 0.744 ± 0.066 | 0.759 ± 0.051 | 19.5 | 18.5 | 5.4 |
| weekend_missing | robust_z | 0.733 ± 0.101 | 0.856 ± 0.076 | 18.8 | 10.6 | 2.6 |
| weekend_missing | ewma | 0.774 ± 0.081 | 0.761 ± 0.075 | 11.1 | 10.7 | 4.6 |
| weekend_missing | cusum | 0.172 ± 0.200 | 0.013 ± 0.040 | 40.7 | 43.7 | 21.0 |
| weekend_missing | cusum_k15 | 0.421 ± 0.205 | 0.658 ± 0.140 | 33.8 | 23.8 | 12.3 |
| weekend_missing | cusum_pw | 0.753 ± 0.080 | 0.759 ± 0.063 | 18.6 | 18.6 | 5.7 |

### Bulk-tail rolling threshold (context only), harm_dw3, event F1 / cost per 1k

| scenario | robust_z | ewma | cusum | cusum_k15 | cusum_pw |
| --- | ---: | ---: | ---: | ---: | ---: |
| weekly | 0.888 / 9.4 | 0.785 / 9.3 | 0.345 / 36.1 | 0.919 / 7.4 | 0.653 / 23.3 |
| weekend | 0.866 / 10.6 | 0.777 / 10.1 | 0.150 / 41.1 | 0.726 / 19.4 | 0.635 / 24.2 |
| weekend_missing | 0.860 / 10.8 | 0.767 / 10.5 | 0.174 / 40.6 | 0.724 / 19.0 | 0.638 / 24.8 |

### Paired per-seed effects (10 seeds; bootstrap 95% CI; exact sign test), static threshold

| comparison (b - a) | scenario | slice | metric | mean diff | 95% CI | seeds with diff > 0 | sign p |
| --- | --- | --- | --- | ---: | :---: | ---: | ---: |
| harm_dw3 - harm_dw | weekend | robust_z | event_f1 | +0.113 | [+0.089, +0.137] | 10/10 | 0.002 |
| harm_dw3 - harm_dw | weekend_missing | robust_z | event_f1 | +0.123 | [+0.068, +0.179] | 9/10 | 0.021 |
| harm_dw3 - harm_dw | weekly | robust_z | event_f1 | +0.008 | [-0.018, +0.037] | 5/10 | 1.000 |
| harm_dw3 - harm_dw | weekend | ewma | event_f1 | -0.007 | [-0.036, +0.021] | 4/10 | 0.754 |
| harm_dw3 - harm_dw | weekend_missing | ewma | event_f1 | -0.013 | [-0.042, +0.014] | 5/10 | 1.000 |
| harm_dw3 - harm_dw | weekly | ewma | event_f1 | -0.018 | [-0.038, +0.001] | 2/10 | 0.109 |
| cusum_pw - cusum_k15 | weekend | harm_dw | event_f1 | +0.294 | [+0.187, +0.403] | 9/10 | 0.021 |
| cusum_pw - cusum_k15 | weekend_missing | harm_dw | event_f1 | +0.332 | [+0.191, +0.474] | 9/10 | 0.021 |
| cusum_pw - cusum_k15 | weekly | harm_dw | event_f1 | -0.026 | [-0.103, +0.049] | 5/10 | 1.000 |
| cusum_pw - cusum_k15 | weekend | harm_dw | cost_per_1k | -13.427 | [-17.619, -8.779] | 0/10 | 0.002 |
| cusum_pw - cusum_k15 | weekend_missing | harm_dw | cost_per_1k | -15.233 | [-20.666, -9.300] | 1/10 | 0.021 |
| cusum_pw - cusum_k15 | weekly | harm_dw | cost_per_1k | +2.129 | [-2.711, +7.061] | 5/10 | 1.000 |
| cusum_pw - robust_z | weekend | harm_dw | event_f1 | +0.006 | [-0.041, +0.056] | 6/10 | 0.754 |
| cusum_pw - robust_z | weekend_missing | harm_dw | event_f1 | +0.020 | [-0.033, +0.080] | 6/10 | 0.754 |
| cusum_pw - robust_z | weekly | harm_dw | event_f1 | -0.133 | [-0.163, -0.103] | 0/10 | 0.002 |
| cusum_pw - cusum_k15 | weekend | harm_dw3 | event_f1 | +0.050 | [-0.023, +0.126] | 5/10 | 0.727 |
| cusum_pw - cusum_k15 | weekend_missing | harm_dw3 | event_f1 | +0.102 | [+0.035, +0.169] | 8/10 | 0.109 |
| cusum_pw - cusum_k15 | weekly | harm_dw3 | event_f1 | -0.034 | [-0.090, +0.020] | 3/10 | 1.000 |
| cusum_pw - cusum_k15 | weekend | harm_dw3 | cost_per_1k | -3.531 | [-7.833, +0.547] | 3/10 | 0.344 |
| cusum_pw - cusum_k15 | weekend_missing | harm_dw3 | cost_per_1k | -5.208 | [-9.272, -1.200] | 2/10 | 0.109 |
| cusum_pw - cusum_k15 | weekly | harm_dw3 | cost_per_1k | +2.220 | [-1.564, +6.143] | 4/10 | 0.754 |
| cusum_pw - raw k 0.5 | weekend | harm_dw3 | event_f1 | +0.732 | [+0.681, +0.775] | 10/10 | 0.002 |
| cusum_pw - raw k 0.5 | weekend_missing | harm_dw3 | event_f1 | +0.747 | [+0.684, +0.792] | 10/10 | 0.002 |
| cusum_pw - raw k 0.5 | weekly | harm_dw3 | event_f1 | +0.696 | [+0.582, +0.782] | 10/10 | 0.002 |
| cusum_pw - robust_z | weekend | harm_dw3 | event_f1 | -0.092 | [-0.138, -0.047] | 1/10 | 0.021 |
| cusum_pw - robust_z | weekend_missing | harm_dw3 | event_f1 | -0.096 | [-0.136, -0.058] | 0/10 | 0.002 |
| cusum_pw - robust_z | weekly | harm_dw3 | event_f1 | -0.134 | [-0.164, -0.107] | 0/10 | 0.002 |

### Decisions

- **H1 passed: ships ON** as `streaming.weekly_harmonic_profile()` (daily 1 + weekly 3 harmonics). On the weekend dip, robust z goes from 0.738 to 0.851 (+0.113, CI [+0.089, +0.137], 10/10 seeds, p = 0.002) and its cost per 1k from 18.7 to 11.1. On the sinusoidal week it changes nothing measurable (+0.008, CI [-0.018, +0.037], 5/10). With 5% missing data the gain holds (+0.123, 9/10). **EWMA does not benefit** (-0.007 on `weekend`, -0.018 on `weekly`, 2/10 seeds, CI [-0.038, +0.001]): it tracks a slow cycle itself, and the extra parameters add a little RLS noise.
- **H2 failed: ships OFF.** `PrewhitenedCUSUM` stays a tested option and `cusum_k15` stays the recommended CUSUM. On `harm_dw3` the prewhitened CUSUM is behind on the sinusoidal week (-0.034, CI [-0.090, +0.020], 3/10 seeds; cost +2.2 per 1k, over the 5% budget). On `weekend` it is ahead in the mean (+0.050) but wins only 5/10 seeds. Both failure conditions are real, not borderline on one seed.
- **What prewhitening does deliver** (reported, not decided): it makes the textbook allowance usable without tuning (+0.70 to +0.75 F1 over raw k = 0.5 on every scenario, 10/10 seeds). It is also **robust to a misfit de-seasonaliser**: with the one-harmonic profile on the weekend dip, `cusum_k15` collapses to 0.450 while `cusum_pw` keeps 0.744 (+0.294, CI [+0.187, +0.403], 9/10 seeds; cost -13.4 per 1k). Its F1 barely moves between the two profiles (0.744 vs 0.759). The reason is that differencing against phi z_(t-1) removes most of a slow leftover cycle. So the tuned k = 1.5 wins when the seasonal model is right and loses badly when it is wrong.
- **Robust z is still the best single detector.** With the recommended profile it beats `cusum_pw` by 0.09-0.13 F1 on every scenario (0-1/10 seeds for CUSUM) at lower cost. Under the bulk-tail rolling threshold, `cusum_k15` reaches 0.919 on the sinusoidal week (better than robust z's 0.888) but only 0.726 on the weekend dip, and `cusum_pw` loses under that threshold (0.63-0.65): the innovation CUSUM's tail is not well described by the exponential family the rule assumes.

### Test design (slice 5)

- `weekend_shape`: zero mean, range 2, dipped weekend, short ramps, real power beyond the first harmonic; the default stream is bit-identical to slice 4 and the weekend stream differs only by the shape.
- `PrewhitenedCUSUM`: phi recovery and whitening on AR(1), a null 99.5% tail under half that of raw k = 0.5, a 2-sd step found within 60 steps, near-identity on i.i.d. input, the exact phi^g bridge over gaps, and validation.
- Per-period harmonics: column count, int/tuple equivalence, a lower weekend-dip residual sd with three weekly harmonics. The factory reproduces slice-4 `harm_dw` with `harmonics=(1, 1)`, and the harness uses it.
- Harness: pre-registered rules and disjoint seeds, causality of `harm_dw3`, row structure and `decide` on dev seeds, a script smoke test on two dev seeds, and a 4-seed re-check of every directional claim above.

### Weaknesses (slice 5)

- The weekend dip is one synthetic shape at a known 672-step period. There are no holidays, no drifting period and no period estimation. Three weekly harmonics were fixed a priori, not selected, and a sharper dip would need more.
- H2 failed under its own rule. The prewhitened CUSUM's misfit robustness is a post-hoc reading of reported numbers, not a pre-registered claim. Its exponential bulk-tail threshold fits poorly (F1 0.63-0.65 rolling vs 0.76 static).
- The prewhitening model is AR(1) because the simulator is AR(1) by construction. Real noise with longer memory or heavy tails would need a higher-order or robust fit, and phi is estimated once on the reference window and never updated.
- `cusum_k15` is still tuned to this simulator, and its F1 std is 0.13-0.21 across seeds.
- Still synthetic: one noise model, no overlapping incidents, no multi-stream correlation, and alarm costs are a stylised model.

---

## Slice 4 hypotheses

1. A second, longer cycle (weekly over daily) leaks into a one-period de-seasonaliser as level drift. Two sin/cos terms per extra period, fitted by robust recursive least squares, should remove it at no cost when there is no such cycle.
2. The plain trailing-rank rolling threshold of slice 3 is too conservative because ~5% anomalies sit in its own window. A tail model fitted to the *bulk* quantiles (80% / 90%) should restore the false-alarm rate without labels.
3. Slice 3 called CUSUM unusable under drift. Part of that may be the reference (a fixed one drifts away; an adaptive one absorbs the shift). A reference that adapts only while calm and freezes while alarmed should fix both.
4. A second suspect for CUSUM's weakness: with AR(1) noise (phi = 0.6) the textbook allowance k = 0.5 is far too small.

## Slice 4 method

- **Stream**: slice-3 `drift` (trend, random-walk baseline, +50% seasonal amplitude) plus, for `weekly` and `weekly_missing`, a 672-step sinusoid of amplitude 1.5 (`season2_period`, `season2_amp`; off by default, so slices 1-3 streams are unchanged). `weekly_missing` also drops 5% of points in gaps. Same events and labels as before; the cycle is not an anomaly.
- **De-seasonalisers** (all initialised on the fit window, then causal): `static` and `online` as in slice 3; `harm_d` = `OnlineHarmonicProfile` with period 96; `harm_dw` = periods 96 and 672. The profile is a level plus one sin/cos pair per period, Huber-IRLS on the fit window, then RLS with forgetting 0.995 (memory ~200 steps) on innovations clipped at 2 sigma.
- **Detectors**: EWMA, robust z, the slice-2 fixed-reference CUSUM at k = 0.5 (`cusum`) and k = 1.5 (`cusum_k15`), `FrozenReferenceCUSUM` at the same two allowances (reference mean/scale adapt only while both sums are below 2, re-anchor after 150 frozen steps) and the slice-3 variance detector.
- **Thresholds** (target FAR 0.5%): `static_quantile`, `rolling_quantile` (plain trailing rank) and `rolling_rescaled` as in slice 3; `rolling_bulk` = label-free trailing window of 1,200, refreshed every 50 steps, threshold from a half-normal tail (EWMA, robust z) or exponential tail (CUSUM, variance) fitted to the 80% and 90% quantiles. The tail family follows the score type and was fixed before the evaluation seeds were run.
- **Seeds**: hyper-parameters (forgetting 0.995, anchors 80/90, freeze level 2, k = 1.5) were chosen on development seeds 100-105 only. All tables are 10 evaluation seeds (0-9), out of sample on the test window. Costs, FAR and paired statistics are defined as in slice 3.

## Slice 4 results

### Event F1 / point FAR / cost per 1k by de-seasonaliser, held-out FAR-quantile threshold (test window, mean ± std, 10 seeds)

| scenario | detector | static F1 | online F1 | harm_d F1 | harm_dw F1 | online FAR | harm_dw FAR | cost/1k online | cost/1k harm_dw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drift | ewma | 0.721 ± 0.052 | 0.789 ± 0.057 | 0.785 ± 0.063 | 0.797 ± 0.055 | 0.004 | 0.004 | 9.2 | 8.8 |
| drift | robust_z | 0.869 ± 0.036 | 0.908 ± 0.024 | 0.895 ± 0.032 | 0.897 ± 0.022 | 0.004 | 0.005 | 7.4 | 7.9 |
| drift | cusum | 0.780 ± 0.329 | 0.139 ± 0.206 | 0.106 ± 0.165 | 0.157 ± 0.212 | 0.015 | 0.008 | 41.4 | 41.1 |
| drift | cusum_k15 | 0.742 ± 0.238 | 0.422 ± 0.311 | 0.420 ± 0.295 | 0.502 ± 0.216 | 0.009 | 0.004 | 33.3 | 30.6 |
| drift | cusum_frozen | 0.212 ± 0.204 | 0.214 ± 0.194 | 0.237 ± 0.245 | 0.329 ± 0.242 | 0.021 | 0.046 | 39.9 | 37.3 |
| drift | cusum_frozen_k15 | 0.348 ± 0.280 | 0.529 ± 0.267 | 0.542 ± 0.221 | 0.596 ± 0.205 | 0.006 | 0.008 | 29.2 | 25.9 |
| drift | variance | 0.545 ± 0.107 | 0.540 ± 0.107 | 0.536 ± 0.101 | 0.533 ± 0.099 | 0.011 | 0.010 | 29.7 | 30.0 |
| weekly | ewma | 0.729 ± 0.078 | 0.800 ± 0.049 | 0.779 ± 0.040 | 0.809 ± 0.039 | 0.003 | 0.004 | 10.3 | 8.4 |
| weekly | robust_z | 0.782 ± 0.084 | 0.798 ± 0.080 | 0.827 ± 0.064 | 0.897 ± 0.023 | 0.007 | 0.006 | 16.2 | 7.9 |
| weekly | cusum | 0.679 ± 0.305 | 0.262 ± 0.249 | 0.264 ± 0.256 | 0.108 ± 0.197 | 0.113 | 0.000 | 38.3 | 41.9 |
| weekly | cusum_k15 | 0.454 ± 0.207 | 0.398 ± 0.290 | 0.509 ± 0.241 | 0.790 ± 0.147 | 0.011 | 0.003 | 31.8 | 15.8 |
| weekly | cusum_frozen | 0.097 ± 0.098 | 0.063 ± 0.108 | 0.075 ± 0.118 | 0.194 ± 0.185 | 0.021 | 0.028 | 43.8 | 40.5 |
| weekly | cusum_frozen_k15 | 0.203 ± 0.176 | 0.197 ± 0.282 | 0.170 ± 0.228 | 0.599 ± 0.208 | 0.025 | 0.008 | 39.3 | 25.5 |
| weekly | variance | 0.522 ± 0.094 | 0.531 ± 0.098 | 0.537 ± 0.101 | 0.533 ± 0.099 | 0.011 | 0.011 | 29.9 | 29.9 |
| weekly_missing | ewma | 0.735 ± 0.060 | 0.769 ± 0.058 | 0.791 ± 0.051 | 0.812 ± 0.061 | 0.005 | 0.005 | 10.7 | 7.9 |
| weekly_missing | robust_z | 0.770 ± 0.109 | 0.785 ± 0.091 | 0.815 ± 0.062 | 0.891 ± 0.028 | 0.008 | 0.005 | 16.8 | 8.1 |
| weekly_missing | cusum | 0.591 ± 0.242 | 0.268 ± 0.246 | 0.270 ± 0.239 | 0.132 ± 0.262 | 0.117 | 0.002 | 37.9 | 40.8 |
| weekly_missing | cusum_k15 | 0.426 ± 0.197 | 0.403 ± 0.300 | 0.449 ± 0.281 | 0.773 ± 0.145 | 0.014 | 0.003 | 31.1 | 16.5 |
| weekly_missing | cusum_frozen | 0.087 ± 0.083 | 0.086 ± 0.120 | 0.158 ± 0.182 | 0.064 ± 0.139 | 0.035 | 0.018 | 42.7 | 42.8 |
| weekly_missing | cusum_frozen_k15 | 0.178 ± 0.183 | 0.230 ± 0.277 | 0.247 ± 0.244 | 0.531 ± 0.173 | 0.034 | 0.006 | 38.5 | 29.2 |
| weekly_missing | variance | 0.507 ± 0.115 | 0.519 ± 0.108 | 0.513 ± 0.108 | 0.512 ± 0.109 | 0.011 | 0.011 | 30.4 | 30.6 |

### Threshold protocols, weekly scenario, harm_dw residuals (mean over 10 seeds)

| detector | protocol | event F1 | point FAR | cost / 1k |
| --- | --- | ---: | ---: | ---: |
| ewma | static_quantile | 0.809 | 0.0040 | 8.4 |
| ewma | rolling_quantile | 0.712 | 0.0003 | 19.2 |
| ewma | rolling_rescaled | 0.807 | 0.0049 | 8.0 |
| ewma | rolling_bulk | 0.812 | 0.0040 | 8.1 |
| robust_z | static_quantile | 0.897 | 0.0055 | 7.9 |
| robust_z | rolling_quantile | 0.646 | 0.0000 | 24.1 |
| robust_z | rolling_rescaled | 0.886 | 0.0064 | 8.4 |
| robust_z | rolling_bulk | 0.893 | 0.0020 | 8.7 |
| cusum | static_quantile | 0.108 | 0.0001 | 41.9 |
| cusum | rolling_quantile | 0.330 | 0.0024 | 37.5 |
| cusum | rolling_rescaled | 0.190 | 0.1281 | 54.7 |
| cusum | rolling_bulk | 0.334 | 0.0052 | 36.3 |
| cusum_k15 | static_quantile | 0.790 | 0.0028 | 15.8 |
| cusum_k15 | rolling_quantile | 0.487 | 0.0009 | 31.6 |
| cusum_k15 | rolling_rescaled | 0.790 | 0.0028 | 15.8 |
| cusum_k15 | rolling_bulk | 0.929 | 0.0050 | 6.4 |
| cusum_frozen | static_quantile | 0.194 | 0.0277 | 40.5 |
| cusum_frozen | rolling_quantile | 0.299 | 0.0363 | 38.8 |
| cusum_frozen | rolling_rescaled | 0.170 | 0.0286 | 41.4 |
| cusum_frozen | rolling_bulk | 0.185 | 0.0155 | 41.1 |
| cusum_frozen_k15 | static_quantile | 0.599 | 0.0080 | 25.5 |
| cusum_frozen_k15 | rolling_quantile | 0.290 | 0.0013 | 37.3 |
| cusum_frozen_k15 | rolling_rescaled | 0.599 | 0.0080 | 25.5 |
| cusum_frozen_k15 | rolling_bulk | 0.577 | 0.0060 | 26.9 |
| variance | static_quantile | 0.533 | 0.0109 | 29.9 |
| variance | rolling_quantile | 0.383 | 0.0006 | 35.8 |
| variance | rolling_rescaled | 0.508 | 0.0365 | 31.2 |
| variance | rolling_bulk | 0.351 | 0.0021 | 35.6 |

### Paired per-seed effects (10 seeds; bootstrap 95% CI; exact sign test)

| comparison (b - a) | scenario | detector | metric | mean diff | 95% CI | seeds with diff > 0 | sign p |
| --- | --- | --- | --- | ---: | :---: | ---: | ---: |
| harm_dw - online | drift | ewma | event_f1 | +0.008 | [-0.028, +0.043] | 6/10 | 0.754 |
| harm_dw - online | drift | robust_z | event_f1 | -0.010 | [-0.033, +0.011] | 5/10 | 1.000 |
| harm_dw - online | weekly | ewma | event_f1 | +0.009 | [-0.029, +0.048] | 5/10 | 1.000 |
| harm_dw - online | weekly | robust_z | event_f1 | +0.099 | [+0.051, +0.147] | 9/10 | 0.021 |
| harm_dw - online | drift | ewma | cost_per_1k | -0.363 | [-1.827, +1.089] | 5/10 | 1.000 |
| harm_dw - online | drift | robust_z | cost_per_1k | +0.455 | [-0.845, +1.846] | 4/10 | 0.754 |
| harm_dw - online | weekly | ewma | cost_per_1k | -1.937 | [-4.332, +0.356] | 3/10 | 0.344 |
| harm_dw - online | weekly | robust_z | cost_per_1k | -8.270 | [-11.692, -4.765] | 1/10 | 0.021 |
| harm_dw - harm_d | drift | robust_z | event_f1 | +0.002 | [-0.011, +0.018] | 4/10 | 0.754 |
| harm_dw - harm_d | weekly | robust_z | event_f1 | +0.071 | [+0.028, +0.113] | 9/10 | 0.021 |
| rolling_bulk - static thr | weekly | ewma | event_f1 | +0.003 | [-0.016, +0.023] | 5/10 | 1.000 |
| rolling_bulk - static thr | weekly | robust_z | event_f1 | -0.004 | [-0.027, +0.018] | 5/10 | 1.000 |
| rolling_bulk - static thr | weekly | cusum_k15 | event_f1 | +0.139 | [+0.063, +0.220] | 7/10 | 0.016 |
| rolling_bulk - static thr | weekly | variance | event_f1 | -0.183 | [-0.320, -0.069] | 1/10 | 0.125 |
| rolling_bulk - plain rolling rank | weekly | ewma | event_f1 | +0.100 | [+0.018, +0.187] | 7/10 | 0.344 |
| rolling_bulk - plain rolling rank | weekly | robust_z | event_f1 | +0.247 | [+0.201, +0.296] | 10/10 | 0.002 |
| rolling_bulk - rescaled | weekly | ewma | event_f1 | +0.005 | [-0.044, +0.050] | 5/10 | 1.000 |
| rolling_bulk - rescaled | weekly | robust_z | event_f1 | +0.007 | [-0.019, +0.030] | 6/10 | 0.754 |
| CUSUM k 1.5 - k 0.5 | drift | see comparison | event_f1 | +0.346 | [+0.185, +0.507] | 8/10 | 0.039 |
| CUSUM k 1.5 - k 0.5 | weekly | see comparison | event_f1 | +0.682 | [+0.502, +0.836] | 10/10 | 0.002 |
| frozen - fixed ref (k 1.5) | drift | see comparison | event_f1 | +0.093 | [-0.076, +0.301] | 5/10 | 1.000 |
| frozen - fixed ref (k 1.5) | weekly | see comparison | event_f1 | -0.192 | [-0.248, -0.133] | 0/10 | 0.002 |
| frozen - fixed ref (k 0.5) | drift | see comparison | event_f1 | +0.173 | [+0.046, +0.328] | 6/10 | 0.289 |
| frozen - fixed ref (k 0.5) | weekly | see comparison | event_f1 | +0.086 | [+0.011, +0.178] | 4/10 | 0.688 |
| CUSUM k 1.5 - robust z | drift | see comparison | event_f1 | -0.395 | [-0.542, -0.279] | 0/10 | 0.002 |
| CUSUM k 1.5 - robust z | weekly | see comparison | event_f1 | -0.107 | [-0.191, -0.030] | 3/10 | 0.344 |

### Forgetting factor sensitivity (harm_dw, weekly, static threshold, robust z / cusum_k15 event F1)

| forgetting | memory (steps) | robust_z F1 | robust_z cost/1k | cusum_k15 F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.98 | 50 | 0.884 | 9.2 | 0.822 |
| 0.99 | 100 | 0.900 | 7.9 | 0.794 |
| 0.995 | 200 | 0.897 | 7.9 | 0.790 |
| 0.999 | 1000 | 0.891 | 8.2 | 0.770 |

### Reading the results

- **H1 supported where the cycle exists, neutral where it does not.** With a weekly cycle, robust z with the one-period online profile drops from 0.908 (drift only) to 0.798 event F1 (cost per 1k 7.4 to 16.2). Adding the 672-step terms brings it to 0.897 (+0.099, CI [+0.051, +0.147], 9/10 seeds, p = 0.021; cost 7.9, -8.3 per 1k). Without a weekly cycle the extra terms change nothing measurable (robust z -0.010, CI [-0.033, +0.011]; EWMA +0.008). EWMA gains little (+0.009, CI covers 0), because it adapts quickly to a slow cycle by itself. A daily-only harmonic profile (`harm_d`) is only modestly better than the per-phase `online` profile (0.827 vs 0.798 on weekly) and clearly behind `harm_dw` (-0.071 vs it, 9/10 seeds); the benefit is mainly the second period, not the RLS.
- **H2 supported for z-type scores.** The plain rolling rank gives robust z a point FAR of 0.0000 and F1 0.646 on `weekly`. The bulk-tail rolling threshold gives 0.893 at point FAR 0.0020 with no labels (+0.247 over the plain rank, 10/10 seeds, p = 0.002) and ties both the static held-out threshold (-0.004, CI [-0.027, +0.018]) and the rescaled one (+0.007). It also helps the accumulated CUSUM score (`cusum_k15` 0.929 vs 0.790, +0.139, 7/10 seeds, p = 0.016). **It hurts the variance detector** (0.351 vs 0.533, -0.183, 1/10 seeds) because that log-ratio score is neither half-normal nor exponential in the tail; it is a model, and the realised FAR (0.002) shows it is conservative there. For EWMA the gain over the plain rank is +0.100 (CI [+0.018, +0.187], 7/10 seeds, p = 0.344).
- **H3 rejected.** Freezing the reference does not rescue CUSUM. At k = 0.5 the frozen version is still unusable (0.194 on `weekly`, 0.329 on `drift`, both with huge variance; vs 0.108 and 0.157 fixed). At k = 1.5 it is worse than the fixed reference on `weekly` (-0.192, CI [-0.248, -0.133], 0/10 seeds, p = 0.002) and indistinguishable on `drift` (+0.093, CI [-0.076, +0.301]). Once the residuals are de-seasonalised properly there is little drift left for an adaptive reference to remove, and freezing delays the re-anchor after real shifts. `FrozenReferenceCUSUM` stays in the package as a tested but not recommended option.
- **H4 supported, and it is the main CUSUM finding.** Raising the allowance from 0.5 to 1.5 lifts CUSUM event F1 by +0.346 on `drift` (8/10 seeds, p = 0.039) and +0.682 on `weekly` (10/10, p = 0.002) at `harm_dw`: 0.108 to 0.790. With the bulk-tail rolling threshold `cusum_k15` reaches 0.929 and cost 6.4 per 1k, the best number in the table on `weekly`. Slice 3's "CUSUM is unusable under drift" was therefore mostly a tuning statement about k = 0.5 on autocorrelated noise plus a drifting fit-once reference. Caveats: on `drift` (no weekly cycle) `cusum_k15` is still weak and noisy (0.502 ± 0.216 at `harm_dw`) while robust z stays at 0.897, so CUSUM at k = 1.5 is still behind robust z there (-0.395, 0/10 seeds); on `weekly` the gap is -0.107 (CI [-0.191, -0.030], 3/10, p = 0.344). The k = 1.5 value was chosen on development seeds and the noise model is AR(1) by construction.
- **Forgetting factor**: 0.98 to 0.999 moves robust z F1 only between 0.884 and 0.900; CUSUM prefers shorter memory (0.822 at 0.98 vs 0.770 at 0.999), i.e. faster tracking also absorbs the per-step noise structure. 0.995 is a compromise, not an optimum.

### Test design (slice 4)

- Stream: `season2_*` off reproduces the old stream bit-for-bit; on, it is an exact additive sinusoid and leaves labels untouched.
- `OnlineHarmonicProfile`: coefficient recovery on a noiseless-ish series, weekly cycle removal where the one-period profile leaves sd > 0.55, growing amplitude plus ramp tracking, causality (future rewrite), a 30-sd spike barely moves the state, a 40-step 10-sd shift is not absorbed within the event, gaps and validation.
- `FrozenReferenceCUSUM`: a 4-sd ramp that sends the fixed-reference CUSUM to alarm on >50% of points, freezing keeps a moderate shift visible, re-anchoring after a permanent shift, causality, gaps.
- `bulk_tail_threshold`: closed forms on exponential and |Gaussian| data, 5% contamination, scale drift, missing placeholders, causality, small samples.
- Harness: row structure, reproducibility, test labels cannot move any alarm for any protocol, no look-ahead for all four de-seasonalisers, a 3-seed check of the harmonic benefit, and a 4-seed re-check of every directional claim above.

### Limits (slice 4)

- The weekly cycle is an exact sinusoid at a known period. Real streams have non-sinusoidal weekly shapes (weekend dips), holidays and drifting periods; the harmonic profile would need more harmonics and a period estimate.
- The bulk-tail threshold relies on anomalies filling less than 10% of the window and on the right tail family; the variance detector shows it can fail. Realised FAR must be monitored.
- CUSUM at k = 1.5 was tuned on the AR(1) coefficient of this simulator; its F1 has a std of 0.15-0.25 across seeds and is noticeably worse on the no-weekly stream. The freezable reference did not help and is untuned beyond a 3 x 3 grid on development seeds.
- Still synthetic, one noise model, no overlapping incidents, no multi-stream correlation.

---

## Slice 3 hypotheses

1. Slow drift (a level trend, a wandering baseline, a growing seasonal amplitude) breaks detectors that depend on a fit-once reference. A causal online de-seasonaliser recovers most of the loss and costs little on a stationary stream.
2. A threshold fixed on one held-out window drifts out of calibration. A walk-forward, label-free recalibration should keep the false-alarm rate near target.
3. An explicit variance detector adds variance-burst detection that mean detectors miss.
4. 5% missing data in short gaps costs little if detectors skip gaps instead of imputing them.

## Slice 3 method

- **Stream** (`make_drifting_stream`): the slice-2 stream (same events, same seed) plus a linear level trend of 3 marginal sd over the series, a Gaussian random-walk baseline (step 0.02 sd), and a seasonal amplitude that grows 50%. `drift_missing` also removes 5% of points in gaps of 5-30 (never an event's first point). Labels are unchanged: drift is not an anomaly.
- **Windows and evaluation**: fit 30% / cal 20% / test 50%, in time order. Every number below is out of sample on the test window, 10 seeds, mean ± std.
- **De-seasonalising**: `static` is slice 2's per-phase median profile, fitted once. `online` (`OnlineSeasonalProfile`) is a causal additive Holt-Winters update (level alpha 0.005, season gamma 0.1) with Huber-clipped innovations (2 sigma), initialised on fit and run forward from cal.
- **Detectors** (all `missing="skip"`: a gap scores 0 and leaves the state untouched): EWMA, CUSUM, robust z, the new `RollingVarianceDetector` (log ratio of short- to long-window MAD-scale of first differences), `rz_or_var` (union of robust-z and variance alarms, each at half the rate) and a random control.
- **Thresholds** (target FAR 0.5%): `static_quantile` is slice 2's `cal_quantile`, fixed for the whole test window. `rolling_quantile` is the same rank on the trailing 1,200 observed scores, refreshed every 50 steps, with no labels. `rolling_rescaled` is the static threshold times the trailing-median / cal-median score.
- **Cost** (`alarm_cost`): 1 per false page, 10 per missed event, 0.1 per step of detection delay and 0.02 per alarmed normal step. Without the last term, an alarm that never clears costs almost nothing. These weights are assumptions; components are kept in the long frame.
- **Paired effects**: per-seed differences, percentile bootstrap 95% CI over seeds, exact sign test.

## Slice 3 results

### Held-out FAR-quantile threshold (static_quantile): fit-once vs online de-seasonalising (test window, mean ± std, 10 seeds)

| scenario | detector | event F1, fit-once | event F1, online | point FAR, fit-once | point FAR, online | cost / 1k, fit-once | cost / 1k, online |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stationary | ewma | 0.769 ± 0.065 | 0.790 ± 0.061 | 0.004 | 0.003 | 9.9 ± 3.3 | 9.7 ± 3.9 |
| stationary | cusum | 0.315 ± 0.260 | 0.288 ± 0.307 | 0.064 | 0.024 | 37.9 ± 7.1 | 38.5 ± 7.1 |
| stationary | robust_z | 0.903 ± 0.030 | 0.897 ± 0.025 | 0.005 | 0.005 | 7.5 ± 2.3 | 8.1 ± 2.5 |
| stationary | variance | 0.527 ± 0.094 | 0.536 ± 0.104 | 0.011 | 0.011 | 30.1 ± 4.8 | 29.7 ± 4.9 |
| stationary | rz_or_var | 0.868 ± 0.048 | 0.875 ± 0.042 | 0.010 | 0.009 | 8.9 ± 2.7 | 8.8 ± 3.7 |
| stationary | random | 0.198 ± 0.064 | 0.198 ± 0.064 | 0.006 | 0.006 | 42.4 ± 3.9 | 42.4 ± 3.9 |
| drift | ewma | 0.721 ± 0.052 | 0.789 ± 0.057 | 0.004 | 0.004 | 13.2 ± 2.2 | 9.2 ± 3.1 |
| drift | cusum | 0.780 ± 0.329 | 0.139 ± 0.206 | 0.868 | 0.015 | 18.2 ± 9.1 | 41.4 ± 5.2 |
| drift | robust_z | 0.869 ± 0.036 | 0.908 ± 0.024 | 0.003 | 0.004 | 10.2 ± 2.6 | 7.4 ± 2.7 |
| drift | variance | 0.545 ± 0.107 | 0.540 ± 0.107 | 0.009 | 0.011 | 29.7 ± 5.0 | 29.7 ± 4.9 |
| drift | rz_or_var | 0.865 ± 0.035 | 0.887 ± 0.044 | 0.009 | 0.009 | 10.1 ± 2.3 | 8.4 ± 3.6 |
| drift | random | 0.198 ± 0.064 | 0.198 ± 0.064 | 0.006 | 0.006 | 42.4 ± 3.9 | 42.4 ± 3.9 |
| drift_missing | ewma | 0.714 ± 0.058 | 0.779 ± 0.060 | 0.005 | 0.004 | 13.2 ± 3.5 | 9.1 ± 3.5 |
| drift_missing | cusum | 0.750 ± 0.272 | 0.155 ± 0.188 | 0.868 | 0.012 | 18.2 ± 9.1 | 41.3 ± 4.3 |
| drift_missing | robust_z | 0.872 ± 0.049 | 0.895 ± 0.023 | 0.004 | 0.005 | 9.7 ± 3.0 | 7.8 ± 2.5 |
| drift_missing | variance | 0.537 ± 0.104 | 0.520 ± 0.109 | 0.011 | 0.011 | 29.9 ± 4.8 | 30.3 ± 5.2 |
| drift_missing | rz_or_var | 0.855 ± 0.028 | 0.851 ± 0.057 | 0.009 | 0.010 | 10.5 ± 1.9 | 10.1 ± 3.6 |
| drift_missing | random | 0.194 ± 0.059 | 0.194 ± 0.059 | 0.006 | 0.006 | 42.5 ± 3.8 | 42.5 ± 3.8 |

### Threshold protocols on the drift scenario, online de-seasonalising (mean over 10 seeds)

| detector | protocol | event F1 | point FAR | cost / 1k |
| --- | --- | ---: | ---: | ---: |
| ewma | static_quantile | 0.789 | 0.0036 | 9.2 |
| ewma | rolling_quantile | 0.708 | 0.0003 | 19.4 |
| ewma | rolling_rescaled | 0.764 | 0.0042 | 9.5 |
| cusum | static_quantile | 0.139 | 0.0151 | 41.4 |
| cusum | rolling_quantile | 0.308 | 0.0137 | 38.6 |
| cusum | rolling_rescaled | 0.376 | 0.0537 | 35.4 |
| robust_z | static_quantile | 0.908 | 0.0037 | 7.4 |
| robust_z | rolling_quantile | 0.625 | 0.0000 | 25.0 |
| robust_z | rolling_rescaled | 0.904 | 0.0039 | 7.6 |
| variance | static_quantile | 0.540 | 0.0105 | 29.7 |
| variance | rolling_quantile | 0.405 | 0.0008 | 35.7 |
| variance | rolling_rescaled | 0.508 | 0.0423 | 31.8 |
| random | static_quantile | 0.198 | 0.0061 | 42.4 |
| random | rolling_quantile | 0.184 | 0.0054 | 42.7 |
| random | rolling_rescaled | 0.195 | 0.0126 | 43.1 |

### Paired per-seed effects (10 seeds; bootstrap 95% CI; exact sign test)

| comparison (b - a) | scenario | detector | metric | mean diff | 95% CI | seeds with diff > 0 | sign p |
| --- | --- | --- | --- | ---: | :---: | ---: | ---: |
| online - fit-once | drift | cusum | event_f1 | -0.641 | [-0.907, -0.327] | 1/10 | 0.021 |
| online - fit-once | drift | ewma | event_f1 | +0.068 | [+0.030, +0.106] | 8/10 | 0.109 |
| online - fit-once | drift | robust_z | event_f1 | +0.039 | [+0.014, +0.068] | 9/10 | 0.021 |
| online - fit-once | stationary | cusum | event_f1 | -0.027 | [-0.103, +0.039] | 2/10 | 0.688 |
| online - fit-once | stationary | ewma | event_f1 | +0.021 | [-0.003, +0.044] | 6/10 | 0.754 |
| online - fit-once | stationary | robust_z | event_f1 | -0.006 | [-0.026, +0.016] | 3/10 | 0.344 |
| online - fit-once | drift | cusum | cost_per_1k | +23.216 | [+14.898, +28.933] | 9/10 | 0.021 |
| online - fit-once | drift | ewma | cost_per_1k | -3.979 | [-5.845, -1.809] | 2/10 | 0.109 |
| online - fit-once | drift | robust_z | cost_per_1k | -2.745 | [-4.699, -1.032] | 1/10 | 0.021 |
| online - fit-once | stationary | cusum | cost_per_1k | +0.636 | [-0.828, +2.161] | 4/10 | 1.000 |
| online - fit-once | stationary | ewma | cost_per_1k | -0.205 | [-1.699, +1.475] | 3/10 | 0.344 |
| online - fit-once | stationary | robust_z | cost_per_1k | +0.608 | [-0.859, +1.957] | 7/10 | 0.344 |
| rescaled - static thr | drift | ewma | event_f1 | -0.025 | [-0.045, -0.008] | 1/10 | 0.039 |
| rescaled - static thr | drift | robust_z | event_f1 | -0.003 | [-0.016, +0.009] | 3/10 | 0.727 |
| 5% missing - none | drift vs drift_missing | ewma | event_f1 | -0.011 | [-0.022, -0.000] | 3/10 | 0.344 |
| 5% missing - none | drift vs drift_missing | robust_z | event_f1 | -0.013 | [-0.023, -0.001] | 1/10 | 0.021 |
| rz_or_var - robust_z | drift | robust_z vs rz_or_var | event_f1 | -0.021 | [-0.042, +0.001] | 3/10 | 0.344 |

### Reading the results

- **H1 supported for the adaptive detectors.** Under drift with the fit-once profile, robust z drops from 0.903 to 0.869 event F1 and EWMA from 0.769 to 0.721. The online de-seasonaliser brings them to 0.908 (+0.039, CI [+0.014, +0.068], 9/10 seeds, p = 0.021) and 0.789 (+0.068, 8/10). Cost per 1k falls from 10.2 to 7.4 and from 13.2 to 9.2. On the stationary stream it changes little (robust z -0.006, EWMA +0.021, both CIs cover 0).
- **CUSUM is the exception, in both directions.** With the fit-once profile and its fit-window scale, drift makes CUSUM alarm on 87% of normal test points. Its event F1 of 0.780 is an artefact of one endless alarm segment touching every event; the cost model charges it 18.2 per 1k for the busy time. The online profile fixes the false alarms (point FAR 0.015) but collapses recall (F1 0.139), because CUSUM's accumulated sums need a stable reference and the adaptive level absorbs part of every shift. Neither configuration is usable under drift.
- **H2 rejected as stated.** The label-free rolling quantile is far too conservative: point FAR 0.0000-0.0008 for EWMA, robust z and the variance detector against a 0.5% target, and robust-z F1 falls to 0.625 (cost 25.0 vs 7.4). The trailing window holds events at about 5% prevalence, 10x the target rate, so its tail rank lands inside the event scores. Rescaling the held-out threshold by a trailing median avoids that, but it does not help either: robust z -0.003 (CI covers 0), EWMA -0.025 (1/10 seeds better), and it doubles the random control's FAR (bounded scores make the ratio touchy). Once the de-seasonaliser adapts, the fixed held-out threshold is already close to target (realised FAR 0.0036-0.0037 for EWMA and robust z).
- **H3 not supported here.** The variance detector alone reaches only 0.52-0.55 F1. Its union with robust z is slightly *worse* than robust z alone under drift (-0.021, CI [-0.042, +0.001]), because robust z already catches every variance burst on this stream (slice-2 recall 1.00) and the union pays twice the false-alarm budget. It is kept as a tool and not recommended.
- **H4 supported.** 5% missing data costs robust z -0.013 F1 (CI [-0.023, -0.001]) and EWMA -0.011 under drift with skipping.

### Test design (slice 3)

- Data: zero drift reproduces slice 2 exactly; the trend and amplitude growth are visible late but not early; gaps hit the target fraction and spare event starts.
- Detectors: skip mode scores gaps 0 and matches strict mode on gap-free data; EWMA and CUSUM scores on observed points equal those of the gap-free series. The variance detector is causal, flags a mean-zero x3.5 burst and ignores a 4-sd level shift that robust z sees. The online profile is causal, tracks a doubling amplitude where the static one leaks it, and a 50-sd spike barely moves later residuals.
- Thresholds: rolling thresholds use only the past and no labels; a drifting score scale breaks the static threshold; the rolling quantile is pushed up by 5% events while the rescaled one stays near target.
- Cost: hand-computed components; the busy term prices an always-on alarm that event metrics call perfect.
- Harness: online residuals are causal and equal static ones on fit; erasing every test label leaves every alarm unchanged; robust z beats random; paired-effect arithmetic by hand. `tests/test_drift_readme_claims.py` re-checks each directional claim above at reduced scale (4 seeds).

## Limits / weaknesses (slice 3)

- Still synthetic, with one drift recipe (linear trend + small random walk + linear amplitude growth). Abrupt regime changes, multiple seasonalities and real incident data are untested.
- The online de-seasonaliser's alpha / gamma / clip were set on a toy series in the unit tests, not tuned on the eval grid. A long level-shift event is partly absorbed into the level at a rate capped by the clip.
- No working CUSUM under drift: it needs a re-referencing scheme (for example, a reset with a fresh robust scale after each alarm), which is not built.
- The rolling protocols assume a trailing window is mostly normal. With 5% event prevalence and a 0.5% target, that fails by construction; a censored or event-aware reference was not tried.
- Cost weights (1 / 10 / 0.1 / 0.02) are assumptions. Rankings between the adaptive detectors held at these weights, but were not tested across a weight grid.
- 10 seeds: sign tests bottom out at p = 0.002 and many effects are 1-3 seeds from a tie.

---

## Slice 2 hypotheses

1. On a seasonal, autocorrelated stream, a robust trailing-window z-score catches spikes and variance bursts; CUSUM is needed for small persistent level shifts; no single detector wins on every event type.
2. Point-adjusted (PA) F1 inflates results, enough that a random scorer looks respectable; event-level precision/recall exposes it.
3. Thresholds chosen on a held-out calibration window lose some F1 against a test-tuned "oracle" threshold, and that gap should be reported rather than hidden.
4. LOF beats IsolationForest when anomalies are *local* (near a dense cluster), not when they are global; LOF's `n_neighbors` matters.

## Slice 2 method

- **Stream** (`stream_data.py`): `10 + 2 sin(2 pi t / 96) + AR(1)(phi=0.6, sigma=0.5)`, n=6000, 24 injected non-overlapping events cycling through spike (1-3 pts, 5-8 marginal sd), level shift (20-60 pts, 1.5-3 sd) and variance burst (30-80 pts, innovation sd x3-x4); no events in the first 600 points.
- **Windows**: consecutive fit (30%) / calibration (20%) / test (50%). The seasonal profile (per-phase median) and CUSUM reference come from the fit window; thresholds from the calibration window; every number below is on the test window (~13 events per seed).
- **Detectors** (`streaming.py`, all causal; tested by rewriting the future and checking that past scores do not change): EWMA z (alpha 0.05, Huber-clipped updates), two-sided CUSUM (k = 0.5, MAD-standardised), robust z (median/MAD over a trailing 200-point window that excludes the current point), and a **random** control (i.i.d. uniform scores).
- **Threshold protocols** (`thresholds.py`): `cal_quantile` = finite-sample rank so that 0.5% of label-0 calibration points alarm; `cal_best_f1` = maximise event-F1 on the labelled calibration window; `test_oracle` = maximise event-F1 on the test window itself (optimistic reference only; its grid includes the calibrated thresholds so it upper-bounds them).
- **Metrics** (`event_metrics.py`): point P/R/F1; point-adjusted F1 (Xu et al., 2018); event-level recall (event hit if >= 1 alarm in [start, end + 20]) and precision (share of alarm *segments* touching a tolerance-extended event); detection delay; point false-alarm rate (FAR) on normal points; threshold-free point ROC-AUC.
- **Tabular benchmark** (`benchmark.py`): IsolationForest, LOF (k = 20 and k = 150, standardised), OneClassSVM on `global_offset` (slice-1 data), `local_density` (tight + diffuse clusters, anomalies in a shell near the tight cluster), and `breast_cancer` (public sklearn WDBC in the ODDS-style setup: 357 benign inliers + 21 seeded-random malignant rows). Unsupervised transductive fit; labels only used for ROC-AUC, AP and precision@n_anomalies.
- **Nile** (`stream_eval.nile_cusum_alarms`): annual Aswan flow 1871-1970 from `statsmodels.datasets.nile`; textbook level drop around 1898-1899 (Cobb, 1978).
- 10 seeds throughout; tables report mean ± std across seeds.

## Slice 2 results

Test-window events per seed: 13.2 (min 12, max 15)

### Streaming detectors on the test window (mean ± std, 10 seeds; tolerance 20, target FAR 0.5%)

| detector | protocol | event F1 | event P | event R | PA-F1 | point F1 | point FAR | delay (steps) | point ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ewma | cal_quantile | 0.769 ± 0.065 | 0.699 ± 0.115 | 0.874 ± 0.072 | 0.894 ± 0.063 | 0.122 ± 0.022 | 0.004 ± 0.002 | 2.6 ± 1.9 | 0.610 ± 0.020 |
| ewma | cal_best_f1 | 0.690 ± 0.166 | 0.805 ± 0.167 | 0.689 ± 0.243 | 0.720 ± 0.280 | 0.087 ± 0.052 | 0.003 ± 0.003 | 1.9 ± 1.6 | 0.610 ± 0.020 |
| ewma | test_oracle | 0.842 ± 0.060 | 0.841 ± 0.097 | 0.859 ± 0.100 | 0.883 ± 0.101 | 0.104 ± 0.029 | 0.002 ± 0.001 | 3.1 ± 2.0 | 0.610 ± 0.020 |
| cusum | cal_quantile | 0.315 ± 0.260 | 0.630 ± 0.447 | 0.230 ± 0.209 | 0.268 ± 0.261 | 0.103 ± 0.117 | 0.064 ± 0.091 | 32.9 ± 10.2 | 0.714 ± 0.050 |
| cusum | cal_best_f1 | 0.748 ± 0.109 | 0.758 ± 0.130 | 0.751 ± 0.130 | 0.540 ± 0.054 | 0.342 ± 0.078 | 0.285 ± 0.098 | 12.8 ± 5.7 | 0.714 ± 0.050 |
| cusum | test_oracle | 0.860 ± 0.054 | 0.862 ± 0.107 | 0.876 ± 0.094 | 0.519 ± 0.060 | 0.371 ± 0.047 | 0.333 ± 0.071 | 10.2 ± 4.6 | 0.714 ± 0.050 |
| robust_z | cal_quantile | 0.903 ± 0.030 | 0.887 ± 0.053 | 0.925 ± 0.061 | 0.934 ± 0.034 | 0.402 ± 0.069 | 0.005 ± 0.003 | 3.0 ± 1.6 | 0.821 ± 0.015 |
| robust_z | cal_best_f1 | 0.865 ± 0.058 | 0.940 ± 0.081 | 0.820 ± 0.132 | 0.870 ± 0.094 | 0.315 ± 0.104 | 0.002 ± 0.004 | 3.3 ± 1.5 | 0.821 ± 0.015 |
| robust_z | test_oracle | 0.937 ± 0.028 | 0.917 ± 0.061 | 0.963 ± 0.050 | 0.960 ± 0.035 | 0.365 ± 0.109 | 0.004 ± 0.006 | 4.1 ± 1.9 | 0.821 ± 0.015 |
| random | cal_quantile | 0.198 ± 0.064 | 0.189 ± 0.055 | 0.222 ± 0.085 | 0.270 ± 0.179 | 0.007 ± 0.005 | 0.006 ± 0.002 | 33.8 ± 13.9 | 0.502 ± 0.010 |
| random | cal_best_f1 | 0.352 ± 0.063 | 0.236 ± 0.044 | 0.774 ± 0.264 | 0.632 ± 0.165 | 0.090 ± 0.072 | 0.112 ± 0.149 | 14.5 ± 11.6 | 0.502 ± 0.010 |
| random | test_oracle | 0.417 ± 0.029 | 0.276 ± 0.042 | 0.919 ± 0.153 | 0.681 ± 0.138 | 0.144 ± 0.075 | 0.177 ± 0.168 | 8.3 ± 7.9 | 0.502 ± 0.010 |

### Event recall by injected type (held-out thresholds)

| detector | protocol | spike | level shift | variance burst |
| --- | --- | ---: | ---: | ---: |
| ewma | cal_quantile | 1.00 | 0.63 | 1.00 |
| ewma | cal_best_f1 | 0.95 | 0.39 | 0.78 |
| cusum | cal_quantile | 0.03 | 0.38 | 0.26 |
| cusum | cal_best_f1 | 0.27 | 0.95 | 0.92 |
| robust_z | cal_quantile | 1.00 | 0.78 | 1.00 |
| robust_z | cal_best_f1 | 1.00 | 0.51 | 0.98 |
| random | cal_quantile | 0.12 | 0.13 | 0.34 |
| random | cal_best_f1 | 0.64 | 0.75 | 0.87 |

### Tabular benchmark: ranking quality (mean ± std, 10 seeds)

| dataset | detector | ROC-AUC | average precision | P@n_anom |
| --- | --- | ---: | ---: | ---: |
| global_offset | isolation_forest | 1.000 ± 0.000 | 0.999 ± 0.002 | 0.997 ± 0.009 |
| global_offset | lof_k20 | 0.406 ± 0.060 | 0.084 ± 0.014 | 0.061 ± 0.038 |
| global_offset | lof_k150 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| global_offset | ocsvm | 0.881 ± 0.022 | 0.598 ± 0.028 | 0.536 ± 0.015 |
| local_density | isolation_forest | 0.957 ± 0.008 | 0.390 ± 0.053 | 0.375 ± 0.063 |
| local_density | lof_k20 | 0.998 ± 0.002 | 0.952 ± 0.032 | 0.885 ± 0.065 |
| local_density | lof_k150 | 0.999 ± 0.001 | 0.970 ± 0.045 | 0.980 ± 0.016 |
| local_density | ocsvm | 0.948 ± 0.007 | 0.318 ± 0.026 | 0.320 ± 0.016 |
| breast_cancer | isolation_forest | 0.936 ± 0.017 | 0.575 ± 0.047 | 0.548 ± 0.046 |
| breast_cancer | lof_k20 | 0.912 ± 0.014 | 0.414 ± 0.066 | 0.433 ± 0.091 |
| breast_cancer | lof_k150 | 0.939 ± 0.019 | 0.573 ± 0.052 | 0.552 ± 0.060 |
| breast_cancer | ocsvm | 0.848 ± 0.027 | 0.242 ± 0.058 | 0.243 ± 0.069 |

Seeds where LOF beats IsolationForest on AP: breast_cancer: k20 0.0, k150 0.5; global_offset: k20 0.0, k150 0.1; local_density: k20 1.0, k150 1.0

### Nile (statsmodels, 1871-1970): first two-sided CUSUM alarm (k = 0.5)

| reference years | reference ends | h | ref median | ref robust sd | first alarm |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 1885 | 4 | 1120 | 148.3 | 1901 |
| 15 | 1885 | 5 | 1120 | 148.3 | 1902 |
| 20 | 1890 | 4 | 1115 | 155.7 | 1901 |
| 20 | 1890 | 5 | 1115 | 155.7 | 1902 |
| 25 | 1895 | 4 | 1140 | 133.4 | 1888 |
| 25 | 1895 | 5 | 1140 | 133.4 | 1889 |

### Reading the results

- **H1 mostly supported.** Robust z with a held-out 0.5% FAR threshold gave the best held-out event F1 (0.903 ± 0.030, realised point FAR 0.5%), with spike and variance-burst recall 1.00 and level-shift recall 0.78. EWMA was close on spikes and bursts but weaker on level shifts (0.63). CUSUM ranked level shifts and bursts best under a supervised threshold (recall 0.95 / 0.92) but missed most spikes (0.27).
- **CUSUM's event precision looks fine, but its point FAR does not.** With `cal_best_f1` CUSUM keeps alarming after events end, so 28.5% of normal test points are alarmed (point FAR 0.285). Event precision counts segments, and those long post-event runs touch a (tolerance-extended) event, so event precision alone hides this. Its FAR-quantile threshold failed outright (event F1 0.315 ± 0.260): accumulated scores on the calibration window are not exchangeable with test scores.
- **H2 supported.** The random control reaches PA-F1 0.63-0.68 under F1-tuned thresholds, against event F1 0.35-0.42 and point F1 0.09-0.14. PA-F1 is reported here only beside stricter metrics.
- **H3 supported, with a twist.** Test-oracle thresholds add +0.03 to +0.11 event F1 over the best held-out protocol. Supervised `cal_best_f1` was *worse* than the unsupervised FAR quantile for EWMA and robust z: the calibration window holds only ~5 events, so F1-tuning on it overfits.
- **H4 supported, with a caveat.** LOF k=20 beat IsolationForest on `local_density` in 10/10 seeds (AP 0.952 vs 0.390) but collapsed on `global_offset` (ROC-AUC 0.406). There the 100 planted anomalies form their own cluster, which k=20 treats as normal (masking). k=150 fixes it, but that k was chosen knowing the anomaly count. On public breast-cancer data, IsolationForest beat LOF k=20 in 10/10 seeds (AP 0.575 vs 0.414); LOF k=150 tied IF (0.573, 5/10 seeds).
- **Nile:** with a 15- or 20-year reference, CUSUM first alarms in 1901 (h = 4) or 1902 (h = 5), 3-4 years after the textbook 1898 break. With a 25-year reference ending in 1895, the tighter scale triggers an alarm in 1888, *inside* the reference window (a Phase-I in-sample artefact, not an online detection). The result depends on the choice of reference.

### Test design (slice 2)

- Detectors: causality (past scores unchanged when the future is rewritten), spike score above the 99th background percentile, CUSUM accumulates a 1-sd shift that robust z misses (and keeps alarming after it ends), reset scheme, EWMA clipping prevents a huge spike masking a moderate one 20 steps later, zero-MAD handling, seasonal profile removal.
- Metrics: hand-built cases for point vs PA vs event scoring, tolerance counts late but not early alarms, false-alarm rate arithmetic, and a random-alarm test reproducing the PA-inflation critique (PA-F1 > 0.5 with point F1 < 0.1).
- Thresholds: hand-computed quantile rank; realised FAR on i.i.d. scores averages to target (200 repeats); calibrated thresholds do not change when test labels are rewritten; oracle upper-bounds both calibrated protocols.
- Benchmark: LOF transductive/novelty modes, LOF > IF on local anomalies, LOF k=20 masking vs k=150, breast-cancer loader reproducibility.
- End to end: structure, random control ROC-AUC ~0.5, robust z beats random by > 0.3 event F1, PA flatters random, Nile alarm within 1898-1905 for the 20-year reference and earlier-than-1898 for the 25-year one.

## Limits / weaknesses

From slices 2-3 (the CUSUM bullet is partly superseded by slice 4):

- The stream is synthetic, with a fixed seasonal period, a stationary AR(1) and cleanly separated events. Real streams have drift, missing data, multiple seasonalities and overlapping incidents.
- The calibration window holds ~5 events, so supervised threshold tuning is noisy (cal_best_f1 std up to 0.24 on recall). A longer or rolling calibration would be needed.
- Event-level precision counts alarm segments, not alarmed time. Read it together with point FAR (CUSUM is the cautionary example). Tolerance (20 steps) is a free parameter that favours lagging detectors.
- CUSUM has no reset in the evaluated configuration and is standardised by a fixed fit-window MAD. EWMA slowly absorbs persistent level shifts. Robust z treats a long event as the new baseline once it fills its window. No detector models variance explicitly.
- Tabular benchmark: one public dataset (n = 378, 21 anomalies), so seed variance includes which malignant rows are drawn. `contamination`/`nu` are set to the true prevalence (this only affects binary predictions, not the ranking metrics reported). LOF k=150 is an informed choice, not a tuned one.
- Nile is a single 100-point series with one well-known break. It illustrates reference-window sensitivity and proves nothing about detector quality.
- Slice-1 limits still apply (easy planted offsets, single-seed table below).

---

## Slice 1 (prior): IsolationForest / OneClassSVM precision@k

### Hypothesis

1. IsolationForest / OneClassSVM flag anomalies on synthetic contaminated Gaussian data.
2. Precision@k beats random on a labeled anomaly subset.
3. Contamination / `nu` defaults matter -- report sensitivity honestly.

### Measured results (seed=42, n=1000, 100 anomalies, k=100)

| Method | Setting | Precision@k | Random baseline |
|--------|---------|-------------|-----------------|
| IsolationForest | contamination=0.10 | **0.99** | 0.10 |
| OneClassSVM | nu=0.10 | **0.57** | 0.10 |

#### Contamination / nu sensitivity (same seed, k=100)

| contamination / nu | IForest P@k | OCSVM P@k | Random |
|--------------------|-------------|-----------|--------|
| 0.05 | 0.99 | 0.46 | 0.10 |
| 0.10 | 0.99 | 0.57 | 0.10 |
| 0.15 | 0.99 | 0.65 | 0.10 |
| 0.20 | 0.99 | 0.76 | 0.10 |

IsolationForest ranks almost perfectly on this easy planted-offset task. OneClassSVM improves as `nu` rises toward or above the true prevalence, so defaults are not free.

## Layout

```
src/anomaly_lite/
  data.py            # slice 1 contaminated Gaussian
  detectors.py       # IsolationForest, OneClassSVM, LOF wrappers
  metrics.py         # precision@k, random baseline
  stream_data.py     # labelled seasonal AR(1) stream + contiguous windows
  streaming.py       # causal EWMA / CUSUM (raw, frozen, prewhitened) / robust-z / variance + seasonal and harmonic profiles
  event_metrics.py   # point, point-adjusted, event-level metrics, alarm cost
  thresholds.py      # held-out FAR quantile, best-F1, oracle, walk-forward rolling / rescaled
  benchmark.py       # IF vs LOF vs OCSVM tabular benchmark (incl. breast cancer)
  stream_eval.py     # end-to-end streaming harness + Nile CUSUM
  drift_eval.py      # slice 3: drift / missing data x de-seasonalisers x thresholds x costs
  slice4_eval.py     # slice 4: weekly cycle, harmonic RLS, freezable CUSUM, bulk-tail rolling thresholds
  slice5_eval.py     # slice 5: weekend dip, per-period harmonics, prewhitened CUSUM, pre-registered H1/H2
  slice6_eval.py     # slice 6: Student-t noise, clipped prewhitened CUSUM (OFF), robust-z guardrail; post-hoc breakdown
scripts/             # run_anomaly_slice.py, run_streaming_slice.py, run_drift_slice.py, run_slice4.py, run_slice5.py, run_slice6.py
tests/
```

## License

MIT (demo code).
