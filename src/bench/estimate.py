"""Project the cost and time of the full test run from a pilot run (real calls on dev)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from bench.config import load_run_config
from bench.llm import SpendTracker


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    args = ap.parse_args(argv)
    cfg = load_run_config()
    sc = cfg["scale"]
    n_test = 8 * sc["test_per_category"]
    n_local = 8 * sc["local_subset_per_category"]
    total_cost, total_time = 0.0, defaultdict(float)
    for path in args.runs:
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        gen = rows[0]["generator"]
        local = gen == "gen_open"
        n_q = n_local if local else n_test
        workers = cfg["concurrency"]["local" if local else "api"]
        per = defaultdict(list)
        for r in rows:
            if r["rep"] == 0:
                per[r["method"]].append(r)
        print(f"\n{path.name}  (projecting to {n_q} test questions)")
        for m, rs in sorted(per.items()):
            cost = sum(r.get("cost_usd", 0) for r in rs) / len(rs)
            wall = sum(r["usage"]["wall_s"] for r in rs) / len(rs)
            cached = sum(r["usage"]["cached_tokens"] for r in rs)
            inp = sum(r["usage"]["input_tokens"] for r in rs) or 1
            errs = sum(bool(r["error"]) for r in rs)
            total_cost += cost * n_q
            total_time[gen] += wall * n_q / workers
            print(
                f"  {m:12s} ${cost:.5f}/q -> ${cost * n_q:.3f}; {wall:6.1f}s/q; "
                f"cached {cached / inp:4.0%}; errors {errs}/{len(rs)}"
            )
    spent = SpendTracker.from_config(cfg).spent
    print(f"\nprojected generation cost (test): ${total_cost:.3f}")
    print(f"already spent: ${spent:.3f}; cap ${cfg['budget_usd']}")
    for gen, t in total_time.items():
        print(f"projected wall time {gen}: {t / 60:.0f} min")
    print("Add judging (~$0.06 judge_1 + ~$0.08 judge_2 sample.)")


if __name__ == "__main__":
    main()
