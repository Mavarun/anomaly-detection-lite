#!/usr/bin/env python3
"""Run slice 12 (t5 replication of forgetting 0.999) -> artifacts/slice12_forgetting.csv and slice12_decisions.json;
--posthoc pools slice 11 + 12 seeds from the committed csvs -> artifacts/slice12_posthoc_pooled.csv."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anomaly_lite import slice12_eval as S  # noqa: E402


def posthoc() -> int:
    import pandas as pd

    art = ROOT / "artifacts"
    ph = S.posthoc_pooled(pd.read_csv(art / "slice11_forgetting.csv"), pd.read_csv(art / "slice12_forgetting.csv"))
    ph.round(6).to_csv(art / "slice12_posthoc_pooled.csv", index=False)
    print(ph.round(4).to_string(index=False))
    return 0


def main() -> int:
    if "--posthoc" in sys.argv[1:]:
        return posthoc()
    df = S.run_slice12_grid()
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    df.round(6).to_csv(out / "slice12_forgetting.csv", index=False)
    dec = S.decide(df)
    (out / "slice12_decisions.json").write_text(json.dumps({"preregistered": S.PREREGISTERED, "decision": dec},
                                                           indent=2) + "\n")
    cols = [f"{a}_{m}" for m in ("f1", "precision", "recall", "far", "threshold") for a in ("f995", "f999")]
    print(df.groupby("scenario")[cols].mean().round(4).to_string())
    print(json.dumps(dec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
