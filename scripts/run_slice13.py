#!/usr/bin/env python3
"""Run slice 13 (robust_z scale window 200 vs 600, 30 fresh seeds) -> artifacts/slice13_scale_window.csv and
slice13_decisions.json; --posthoc reads the committed csv -> artifacts/slice13_posthoc.csv."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anomaly_lite import slice13_eval as S  # noqa: E402


def posthoc() -> int:
    import pandas as pd

    art = ROOT / "artifacts"
    ph = S.posthoc(pd.read_csv(art / "slice13_scale_window.csv"))
    ph.round(6).to_csv(art / "slice13_posthoc.csv", index=False)
    print(ph.round(4).to_string(index=False))
    return 0


def main() -> int:
    if "--posthoc" in sys.argv[1:]:
        return posthoc()
    df = S.run_slice13_grid()
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    df.round(6).to_csv(out / "slice13_scale_window.csv", index=False)
    dec = S.decide(df)
    (out / "slice13_decisions.json").write_text(json.dumps({"preregistered": S.PREREGISTERED, "decision": dec},
                                                           indent=2) + "\n")
    cols = [f"{a}_{m}" for m in ("f1", "precision", "recall", "far", "threshold", "scale_cv") for a in S.ARMS]
    print(df.groupby("scenario")[cols].mean().round(4).to_string())
    print(json.dumps(dec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
