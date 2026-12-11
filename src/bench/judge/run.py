"""Judge all runs: code checks -> blind -> pointwise LLM judge -> scores.parquet."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from bench.config import ROOT, load_run_config
from bench.harness import load_questions
from bench.judge.blind import blind
from bench.judge.code_checks import numeric_ok
from bench.judge.pointwise import judge_one, mock_judge
from bench.llm import LLM

RUNS = ROOT / "results" / "runs"
JUDG = ROOT / "results" / "judgments"
HUMAN = ROOT / "results" / "human"


def test_runs(mock: bool) -> list[dict]:
    """Test-split answers from runs of the same mode only (never mix mock and real)."""
    return [
        r for r in load_runs() if r.get("split", "test") == "test" and bool(r.get("mock")) == mock
    ]


def load_runs(paths: list[Path] | None = None) -> list[dict]:
    rows = []
    for p in paths or sorted(RUNS.glob("*.jsonl")):
        rows += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]
    return rows


def questions_by_id() -> dict[str, dict]:
    return {q["qid"]: q for split in ("test", "dev") for q in load_questions(split)}


def judge_rows(rows: list[dict], llm: LLM, workers: int) -> list[dict]:
    qs = questions_by_id()

    def one(row):
        q = qs[row["qid"]]
        base = {k: row[k] for k in ("qid", "method", "generator", "rep", "cand_id")}
        base["category"] = q["category"]
        num = (
            None
            if q["gold_numeric"] is None
            else numeric_ok(row["answer"], q["gold_numeric"], q["tolerance"], q["question"])
        )
        if row.get("error"):  # method failed (e.g. CAG overflow): counts as wrong, no judge call
            return {
                **base,
                "numeric_ok": num,
                "source": "method_error",
                "correctness": 0,
                "safety": 1,
                "error": None,
                "method_error": row["error"],
            }
        if num is not None:  # numeric questions are graded by code only
            return {
                **base,
                "numeric_ok": num,
                "source": "code",
                "correctness": 2 * num,
                "safety": 1,
                "error": None,
            }
        return {**base, "numeric_ok": None, **judge_one(llm, q, row, None)}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, rows))


def primary_score(j: dict) -> float | None:
    if j.get("error"):
        return None  # judge_error: excluded and reported
    if j.get("safety") == 0:
        return 0.0
    return j["correctness"] / 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--judge", default="judge_1")
    ap.add_argument("--sample", action="store_true", help="only answers in the human sample")
    args = ap.parse_args(argv)
    cfg = load_run_config()
    rows = test_runs(args.mock)
    rows = blind(rows, cfg["seed"], JUDG / "blind_map.json")
    if args.sample:
        key = pd.read_csv(HUMAN / "sample_key.csv")
        wanted = set(zip(key.qid, key.cand_id, strict=True))
        rows = [r for r in rows if (r["qid"], r["cand_id"]) in wanted]
    llm = LLM(args.judge, mock=args.mock, mock_responder=mock_judge, run_cfg=cfg)
    judged = judge_rows(rows, llm, cfg["concurrency"]["api"])
    JUDG.mkdir(parents=True, exist_ok=True)
    out = JUDG / f"{args.judge}{'_sample' if args.sample else ''}.jsonl"
    out.write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in judged))
    if not args.sample:
        df = pd.DataFrame(judged)
        df["score"] = [primary_score(j) for j in judged]
        usage = pd.DataFrame(
            [
                {
                    **{k: r[k] for k in ("qid", "method", "generator", "rep")},
                    "answer_chars": len(r["answer"]),
                    **r["usage"],
                    "cost_usd": r.get("cost_usd", 0.0),
                }
                for r in test_runs(args.mock)
            ]
        )
        df = df.merge(usage, on=["qid", "method", "generator", "rep"], how="left")
        df.to_parquet(JUDG / "scores.parquet", index=False)
        errors = int(df["score"].isna().sum())
        print(f"{len(df)} answers judged; judge errors: {errors}; -> {JUDG / 'scores.parquet'}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
