import json

import pytest

from bench.datagen.ledger import build_ledger
from bench.datagen.personas import PERSONAS, write_profile
from bench.datagen.records import mock_text, render_all
from bench.datagen.validate import ValidationError, parse_meals, validate_persona
from bench.llm import LLM


@pytest.fixture(scope="module")
def ledger():
    return build_ledger(PERSONAS[0], seed=42)


def test_ledger_is_deterministic(ledger):
    assert json.dumps(build_ledger(PERSONAS[0], 42)) == json.dumps(ledger)


def test_fact_intervals_supersede_not_delete(ledger):
    targets = [f for f in ledger["facts"] if f["attribute"] == "kcal_target"]
    assert [t["value"] for t in targets] == [1800, 1600]
    assert targets[0]["valid_to"] == targets[1]["valid_from"] == "2026-03-30"
    allergy = next(f for f in ledger["facts"] if f["attribute"] == "allergy")
    assert allergy["value"] == "amendoim" and allergy["source_file"].endswith("_chat.md")


def test_no_peanut_after_allergy(ledger):
    for ds, meals in ledger["meals"].items():
        if ds >= "2026-03-19":
            foods = {i["food"] for m in meals for i in m["items"]}
            assert not foods & {"pacoca", "amendoim"}, ds


def test_render_and_validate_roundtrip(tmp_path, ledger):
    llm = LLM("datagen_1", mock=True, mock_responder=mock_text, log_path=tmp_path / "log.jsonl")
    write_profile(PERSONAS[0], tmp_path)
    render_all(PERSONAS[0], ledger, tmp_path, llm, seed=42, workers=2)
    report = validate_persona(tmp_path, ledger)
    assert report["files"] > 60
    # tamper with one meal quantity -> validation must fail loudly
    ds = next(iter(ledger["meals"]))
    path = tmp_path / "records" / f"{ds}_meals.md"
    text = path.read_text()
    line = next(ln for ln in text.splitlines() if ln[:3] in {f"- {n}" for n in "123456789"})
    path.write_text(text.replace(line, "- 9" + line[3:], 1))
    with pytest.raises(ValidationError):
        validate_persona(tmp_path, ledger)


def test_parse_meals_tolerates_typos():
    text = "## Almoço (12:30)\n- 3 colheres de sopa de arroz bracno\n- 1 colher de sopa de azeite"
    items = parse_meals(text)[0]["items"]
    assert [(i["food"], i["qty"]) for i in items] == [("arroz", 3), ("azeite", 1)]
