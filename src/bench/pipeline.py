"""Run the whole experiment in order (or selected stages)."""

from __future__ import annotations

import argparse
import time

STAGES = ["reference", "data", "questions", "index", "wiki", "pilot", "test", "judge", "analysis"]


def run_stage(stage: str, mock: bool) -> None:
    m = ["--mock"] if mock else []
    if stage == "reference":
        from bench.reference.build import main

        main()
    elif stage == "data":
        from bench.datagen.build import main

        main(m)
    elif stage == "questions":
        from bench.datagen.questions import main

        main()
    elif stage == "index":
        from bench.methods.rag import main

        main(m)
    elif stage == "wiki":
        from bench.wiki.ingest import main

        main(m)
    elif stage == "pilot":
        from bench.run import main

        main([*m, "--split", "dev", "--limit", "10", "--max-reps", "1"])
    elif stage == "test":
        from bench.run import main

        main([*m, "--split", "test"])
    elif stage == "judge":
        from bench.judge import agreement, calibration, run

        run.main(m)
        calibration.export(mock)  # sample for judge_2 now; human scoring is v2 work
        run.main([*m, "--judge", "judge_2", "--sample"])
        agreement.main()
    elif stage == "analysis":
        from bench.analysis import figures, stats, tables

        stats.main()
        figures.main()
        tables.main()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument(
        "--stages",
        nargs="+",
        choices=STAGES,
        default=[s for s in STAGES if s not in ("reference", "pilot")],
    )
    args = ap.parse_args(argv)
    for stage in args.stages:
        t0 = time.perf_counter()
        print(f"\n=== {stage} ===", flush=True)
        run_stage(stage, args.mock)
        print(f"=== {stage} done in {time.perf_counter() - t0:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
