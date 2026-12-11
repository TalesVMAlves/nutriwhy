"""Run methods x generators x split and write results/runs/<run_id>.jsonl."""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from bench.config import ROOT, config_hash, git_commit, load_models_config, load_run_config
from bench.harness import answer, load_questions
from bench.llm import LLM, cost_usd
from bench.methods import ALL, get_method

RUNS = ROOT / "results" / "runs"
AGENTIC = {"grep", "wiki", "wiki_nofallback"}


def mock_responder(messages, tools):
    """Fake generator: agents make one tool call, then everyone answers with a canned text."""
    user = next(m["content"] for m in messages if "Pergunta:" in (m.get("content") or ""))
    question = re.search(r"Pergunta: (.*)", user).group(1)
    if tools and not any(m["role"] == "tool" for m in messages):
        first = "wiki/index.md" if "wiki/index.md" in user else "profile.md"
        return {
            "text": "",
            "tool_calls": [{"id": "c1", "name": "read_file", "arguments": {"path": first}}],
        }
    files = re.findall(
        r"=== (\S+)",
        "".join(m.get("content") or "" for m in messages if m["role"] in ("user", "tool")),
    )
    cites = ", ".join(dict.fromkeys(files)) or "profile.md"
    return f"[mock] Resposta sobre: {question}\nFontes: {cites}"


def local_subset(questions: list[dict], per_category: int, seed: int) -> list[dict]:
    rng = random.Random(f"local-{seed}")
    out = []
    for cat in sorted({q["category"] for q in questions}):
        qs = [q for q in questions if q["category"] == cat]
        out += rng.sample(qs, min(per_category, len(qs)))
    return out


def run_generator(
    gen: str,
    methods: list[str],
    split: str,
    mock: bool,
    cfg: dict,
    limit: int | None = None,
    max_reps: int | None = None,
) -> str:
    questions = load_questions(split)[:limit]
    is_local = load_models_config()["generators"][gen]["model"].startswith("ollama")
    if is_local and split == "test":
        questions = local_subset(questions, cfg["scale"]["local_subset_per_category"], cfg["seed"])
    llm = LLM(gen, mock=mock, mock_responder=mock_responder, run_cfg=cfg)
    run_id = f"{date.today()}_{gen}_{split}{'_mock' if mock else ''}"
    out = RUNS / f"{run_id}.jsonl"
    RUNS.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["qid"], r["method"], r["rep"]))
    reps = cfg["repetitions"]
    jobs = []
    for name in methods:
        method = get_method(name, cfg, mock)
        n = reps["agentic_dev" if split == "dev" else "agentic"] if name in AGENTIC else 1
        n = min(n, max_reps or n)
        jobs += [
            (method, q, rep)
            for q in questions
            for rep in range(n)
            if (q["qid"], method.name, rep) not in done
        ]
    if is_local and not mock and jobs:  # load the model before timing anything
        llm.complete(
            [{"role": "user", "content": "ok"}], max_tokens=1, metadata={"stage": "warmup"}
        )
    lock, common = (
        threading.Lock(),
        {
            "run_id": run_id,
            "split": split,
            "git_commit": git_commit(),
            "mock": mock,
            "config_hash": config_hash(cfg, load_models_config()),
        },
    )

    def work(job):
        method, q, rep = job
        rec = answer(method, q, llm, gen, rep)
        from bench.llm import Usage

        u = Usage(
            **{
                k: rec.usage[k]
                for k in ("input_tokens", "output_tokens", "cached_tokens", "latency_s")
            }
        )
        line = rec.to_json(
            **common,
            pid=q["pid"],
            category=q["category"],
            cost_usd=round(cost_usd(llm.entry, u), 8),
        )
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    workers = cfg["concurrency"]["local" if is_local else "api"]
    t0 = time.perf_counter()
    # CAG first, grouped by persona and date (its cache build happens on the first call)
    jobs.sort(key=lambda j: (j[0].name != "cag", j[1]["pid"], j[1]["asked_at"]))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, jobs))
    print(f"{run_id}: {len(jobs)} answers in {time.perf_counter() - t0:.0f}s -> {out}")
    return run_id


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--generators", nargs="+", default=["gen_prop", "gen_open"])
    ap.add_argument("--methods", nargs="+", default=ALL)
    ap.add_argument("--limit", type=int, help="only the first N questions (pilot)")
    ap.add_argument("--max-reps", type=int, help="cap repetitions (pilot)")
    args = ap.parse_args(argv)
    cfg = load_run_config()
    with ThreadPoolExecutor(len(args.generators)) as pool:
        list(
            pool.map(
                lambda g: run_generator(
                    g, args.methods, args.split, args.mock, cfg, args.limit, args.max_reps
                ),
                args.generators,
            )
        )


if __name__ == "__main__":
    main()
