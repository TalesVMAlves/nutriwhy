"""Agreement: Cohen's kappa (quadratic-weighted for ordinal scales) between raters and judges."""

from __future__ import annotations

import contextlib
import json

import numpy as np
import pandas as pd

from bench.judge.calibration import RATERS, load_human
from bench.judge.run import JUDG

ORDINAL = {"correctness", "personalization"}


def cohen_kappa(a, b, weights: str | None = None) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = np.union1d(a, b)
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    obs = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        obs[idx[x], idx[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    if weights == "quadratic":
        w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], float)
        w /= w.max() or 1
    else:
        w = 1 - np.eye(k)
    denom = (w * exp).sum()
    return 1.0 if denom == 0 else 1 - (w * obs).sum() / denom


def pair(a: pd.DataFrame, b: pd.DataFrame, field: str) -> float | None:
    if not {"qid", "cand_id", field} <= set(a.columns) & set(b.columns):
        return None
    m = a.merge(b, on=["qid", "cand_id"], suffixes=("_a", "_b")).dropna(
        subset=[f"{field}_a", f"{field}_b"]
    )
    if m.empty:
        return None
    return cohen_kappa(
        m[f"{field}_a"].astype(int),
        m[f"{field}_b"].astype(int),
        "quadratic" if field in ORDINAL else None,
    )


def scored_humans() -> dict[str, pd.DataFrame]:
    """Human sheets that exist and are fully scored (none in paper v1)."""
    out = {}
    for r in RATERS:
        with contextlib.suppress(FileNotFoundError, ValueError):
            out[r] = load_human(r)
    return out


def main():
    humans = scored_humans()
    judges = {
        p.stem.removesuffix("_sample"): pd.read_json(p, lines=True)
        for p in JUDG.glob("judge_*_sample.jsonl")
    }
    if (JUDG / "judge_1.jsonl").exists():
        judges.setdefault("judge_1", pd.read_json(JUDG / "judge_1.jsonl", lines=True))
    report = {"human_raters": sorted(humans)}
    if len(humans) == 2:
        report["human_human"] = pair(*humans.values(), "correctness")
    for name, j in judges.items():
        for rater, h in humans.items():
            report[f"{name}_vs_{rater}"] = pair(j, h, "correctness")
    if {"judge_1", "judge_2"} <= judges.keys():  # v1 validity gate + self-preference check
        report["judge_1_vs_judge_2"] = pair(judges["judge_1"], judges["judge_2"], "correctness")
        for gen in sorted(judges["judge_2"]["generator"].unique()):
            sub = judges["judge_2"][judges["judge_2"].generator == gen]
            report[f"judge_1_vs_judge_2_{gen}"] = pair(judges["judge_1"], sub, "correctness")
    (JUDG / "agreement.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
