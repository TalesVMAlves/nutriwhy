import json

from bench.config import ROOT
from bench.datagen.questions import CATEGORIES, SNAPSHOTS, validate
from tests.conftest import needs_data

QDIR = ROOT / "data" / "questions"


@needs_data
def test_frozen_questions_are_valid_and_balanced():
    test = [json.loads(x) for x in (QDIR / "test.jsonl").read_text().splitlines()]
    dev = [json.loads(x) for x in (QDIR / "dev.jsonl").read_text().splitlines()]
    validate(test + dev)
    for c in CATEGORIES:
        assert sum(q["category"] == c for q in test) >= 10
    assert all(q["asked_at"] in SNAPSHOTS for q in test + dev)
    assert not {q["qid"] for q in test} & {q["qid"] for q in dev}


@needs_data
def test_numeric_gold_matches_ledger():
    test = [json.loads(x) for x in (QDIR / "test.jsonl").read_text().splitlines()]
    for q in test:
        if q["question"].startswith("Quantas kcal eu consumi no total no dia"):
            ledger = json.loads((ROOT / "data" / "ledger" / f"{q['pid']}.json").read_text())
            day = q["gold_evidence"][0][8:18]
            assert next(d["kcal"] for d in ledger["daily"] if d["date"] == day) == q["gold_numeric"]
