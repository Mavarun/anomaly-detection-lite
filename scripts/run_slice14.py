#!/usr/bin/env python3
"""Run slice 14 (robust_z scale window 200 vs 600, magnitude rule, 60 fresh seeds) ->
artifacts/slice14_scale_window.csv and slice14_decisions.json;
--posthoc reads the committed csvs (decides nothing) -> artifacts/slice14_posthoc.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anomaly_lite import slice14_eval as S  # noqa: E402


def posthoc() -> int:
    import pandas as pd

    art = ROOT / "artifacts"
    ph = S.posthoc(pd.read_csv(art / "slice14_scale_window.csv"), pd.read_csv(art / "slice13_scale_window.csv"))
    (art / "slice14_posthoc.json").write_text(json.dumps(ph, indent=2) + "\n")
    print(pd.DataFrame(ph["table"]).round(4).to_string(index=False))
    print(json.dumps(ph["guardrail"], indent=2))
    return 0


def main() -> int:
    if "--posthoc" in sys.argv[1:]:
        return posthoc()
    df = S.run_slice14_grid()
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    df.round(6).to_csv(out / "slice14_scale_window.csv", index=False)
    dec = S.decide(df)
    (out / "slice14_decisions.json").write_text(json.dumps({"preregistered": S.PREREGISTERED, "decision": dec},
                                                           indent=2) + "\n")
    cols = [f"{a}_{m}" for m in ("f1", "precision", "recall", "far", "threshold") for a in S.ARMS]
    print(df.groupby("scenario")[cols].mean().round(4).to_string())
    print(json.dumps(dec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
