"""Friedman, Wilcoxon + Holm, McNemar, bootstrap CIs and effect sizes; wiki break-even."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from bench.config import ROOT, load_run_config

JUDG = ROOT / "results" / "judgments"
OUT = ROOT / "results" / "stats"
WIKI = "wiki"


def load_scores() -> pd.DataFrame:
    df = pd.read_parquet(JUDG / "scores.parquet")
    # average repetitions per (question, method, generator); judge errors excluded
    return (
        df.dropna(subset=["score"])
        .groupby(["generator", "method", "qid", "category"], as_index=False)
        .agg(
            score=("score", "mean"),
            cost_usd=("cost_usd", "mean"),
            latency_s=("latency_s", "mean"),
            input_tokens=("input_tokens", "mean"),
            output_tokens=("output_tokens", "mean"),
            answer_chars=("answer_chars", "mean"),
            tool_calls=("tool_calls", "mean"),
        )
    )


def bootstrap_ci(x: np.ndarray, n: int, seed: int) -> tuple[float, float]:
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def rank_biserial(diff: np.ndarray) -> float:
    d = diff[diff != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    pos, neg = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((pos - neg) / (pos + neg))


def compare(wide: pd.DataFrame) -> dict:
    """wide: rows = questions, columns = methods (paired, complete cases)."""
    wide = wide.dropna()
    res = {"n_questions": len(wide)}
    methods = list(wide.columns)
    if len(wide) >= 2 and len(methods) >= 3:
        try:
            res["friedman"] = dict(
                zip(
                    ("stat", "p"),
                    map(float, stats.friedmanchisquare(*[wide[m] for m in methods])),
                    strict=True,
                )
            )
        except ValueError as e:
            res["friedman"] = {"error": str(e)}
    if WIKI not in wide:
        return res
    rows = []
    for m in methods:
        if m == WIKI:
            continue
        diff = (wide[WIKI] - wide[m]).to_numpy()
        try:
            p = float(stats.wilcoxon(wide[WIKI], wide[m], zero_method="zsplit").pvalue)
        except ValueError:
            p = 1.0
        a, b = wide[WIKI] >= 0.75, wide[m] >= 0.75  # binary correct = score 1 (or mean >= .75)
        table = [
            [int((a & b).sum()), int((a & ~b).sum())],
            [int((~a & b).sum()), int((~a & ~b).sum())],
        ]
        rows.append(
            {
                "baseline": m,
                "mean_diff": float(diff.mean()),
                "wilcoxon_p": p,
                "rank_biserial": rank_biserial(diff),
                "mcnemar_p": float(mcnemar(table, exact=True).pvalue),
                "table": table,
            }
        )
    if rows:
        holm = multipletests([r["wilcoxon_p"] for r in rows], method="holm")[1]
        for r, h in zip(rows, holm, strict=True):
            r["wilcoxon_p_holm"] = float(h)
    res["wiki_vs"] = rows
    return res


def summarize(df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    for (gen, method), g in df.groupby(["generator", "method"]):
        lo, hi = bootstrap_ci(g["score"].to_numpy(), n_boot, seed)
        rows.append(
            {
                "generator": gen,
                "method": method,
                "n": len(g),
                "mean": g["score"].mean(),
                "ci_low": lo,
                "ci_high": hi,
                "cost_per_q": g["cost_usd"].mean(),
                "latency_median": g["latency_s"].median(),
                "latency_p95": g["latency_s"].quantile(0.95),
                "input_tokens": g["input_tokens"].mean(),
                "answer_chars": g["answer_chars"].mean(),
                "tool_calls": g["tool_calls"].mean(),
            }
        )
    return pd.DataFrame(rows)


def wiki_build_cost() -> float:
    total = 0.0
    for p in (ROOT / "results" / "ingest").glob("wiki_*.jsonl"):
        total += sum(json.loads(line).get("cost_usd") or 0 for line in p.read_text().splitlines())
    return total


def break_even(summary: pd.DataFrame, build_cost: float) -> list[dict]:
    """#questions after which cumulative Wiki cost (build + queries) < baseline cost."""
    out = []
    for gen, g in summary.groupby("generator"):
        w = g[g.method == WIKI]
        if w.empty:
            continue
        wq = float(w.cost_per_q.iloc[0])
        for _, r in g[g.method.isin(["rag_dense", "rag_hybrid", "cag", "grep"])].iterrows():
            saving = r.cost_per_q - wq
            out.append(
                {
                    "generator": gen,
                    "baseline": r.method,
                    "wiki_cost_per_q": wq,
                    "baseline_cost_per_q": r.cost_per_q,
                    "build_cost": build_cost,
                    "break_even_questions": (build_cost / saving) if saving > 0 else None,
                }
            )
    return out


def main():
    cfg = load_run_config()
    df = load_scores()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = summarize(df, 10_000, cfg["seed"])
    summary.to_csv(OUT / "summary.csv", index=False)
    by_cat = df.groupby(["generator", "category", "method"]).score.mean().reset_index()
    by_cat.to_csv(OUT / "by_category.csv", index=False)
    tests = {}
    for gen, g in df.groupby("generator"):
        wide = g.pivot_table(index="qid", columns="method", values="score")
        tests[gen] = {
            "overall": compare(wide),
            "by_category": {
                cat: compare(gc.pivot_table(index="qid", columns="method", values="score"))
                for cat, gc in g.groupby("category")
            },
        }
    build = wiki_build_cost()
    report = {
        "tests": tests,
        "wiki_build_cost_usd": build,
        "break_even": break_even(summary, build),
    }
    (OUT / "tests.json").write_text(json.dumps(report, indent=1, default=float))
    print(summary.round(3).to_string(index=False))
    print(f"wiki build cost: ${build:.4f}; outputs in {OUT}")


if __name__ == "__main__":
    main()
