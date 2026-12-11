"""Human calibration sample: export blinded CSVs for the two raters, read them back."""

from __future__ import annotations

import argparse
import random

import pandas as pd

from bench.config import load_run_config
from bench.judge.blind import blind
from bench.judge.run import HUMAN, JUDG, questions_by_id, test_runs

RATERS = ("tales", "rafael")
SCORE_COLS = ["correctness", "faithfulness", "personalization", "safety", "abstention", "notes"]


def export(mock: bool = False, n_extra: int = 20) -> pd.DataFrame:
    cfg = load_run_config()
    rows = blind(
        test_runs(mock),
        cfg["seed"],
        JUDG / "blind_map.json",
    )
    qs = questions_by_id()
    rng = random.Random(f"calibration-{cfg['seed']}")
    cells: dict[tuple, list] = {}
    for r in rows:
        if r.get("error") or r["rep"] != 0:
            continue
        cells.setdefault((r["method"], qs[r["qid"]]["category"]), []).append(r)
    picked = [rng.choice(v) for _, v in sorted(cells.items())]  # one per method x category
    rest = [r for v in cells.values() for r in v if r not in picked]
    picked += rng.sample(rest, min(n_extra, len(rest)))
    rng.shuffle(picked)
    sheet = pd.DataFrame(
        [
            {
                "sample_id": f"s{i:03d}",
                "qid": r["qid"],
                "cand_id": r["cand_id"],
                "asked_at": qs[r["qid"]]["asked_at"],
                "question": qs[r["qid"]]["question"],
                "hard_constraints": ", ".join(qs[r["qid"]]["hard_constraints"]),
                "gold_answer": qs[r["qid"]]["gold_answer"],
                "answer": r["answer"],
                **{c: "" for c in SCORE_COLS},
            }
            for i, r in enumerate(picked, 1)
        ]
    )
    HUMAN.mkdir(parents=True, exist_ok=True)
    for rater in RATERS:
        sheet.drop(columns=["qid", "cand_id"]).to_csv(HUMAN / f"sample_{rater}.csv", index=False)
    sheet[["sample_id", "qid", "cand_id"]].to_csv(HUMAN / "sample_key.csv", index=False)
    print(f"{len(sheet)} answers -> {HUMAN}/sample_{{{','.join(RATERS)}}}.csv")
    return sheet


def load_human(rater: str) -> pd.DataFrame:
    key = pd.read_csv(HUMAN / "sample_key.csv")
    df = pd.read_csv(HUMAN / f"sample_{rater}.csv").merge(key, on="sample_id")
    if df["correctness"].isna().any():
        raise ValueError(f"{rater}: unscored rows remain")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export"])
    ap.parse_args()
    export()
