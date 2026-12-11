"""Each method respects asked_at and persona isolation."""

import pytest

from bench.config import load_run_config
from bench.harness import answer, parse_citations
from bench.llm import LLM
from bench.methods import get_method
from bench.run import mock_responder
from tests.conftest import needs_data, needs_index, needs_wikis

Q = {
    "qid": "t1",
    "pid": "p01",
    "category": "aggregation",
    "asked_at": "2026-03-15",
    "question": "Quantas kcal eu consumi no total no dia 10/03/2026?",
    "gold_evidence": ["records/2026-03-10_meals.md", "records/2026-04-20_meals.md"],
}


@pytest.fixture
def llm(tmp_path):
    return LLM(
        "gen_prop", mock=True, mock_responder=mock_responder, log_path=tmp_path / "calls.jsonl"
    )


def files_ok(files):
    for f in files:
        if f.startswith("records/"):
            assert f[8:18] <= Q["asked_at"], f
        assert "p02" not in f


@needs_data
@pytest.mark.parametrize("name", ["closed_book", "oracle", "cag", "grep"])
def test_file_methods_no_leakage(name, llm):
    rec = answer(get_method(name, load_run_config(), mock=True), Q, llm, "gen_prop")
    assert rec.error is None
    files_ok(rec.files_seen)
    if name == "oracle":  # future gold evidence must be dropped, not shown
        assert "records/2026-04-20_meals.md" not in rec.files_seen


@needs_data
@needs_index
@pytest.mark.parametrize("name", ["rag_dense", "rag_hybrid"])
def test_rag_no_leakage(name):
    m = get_method(name, load_run_config(), mock=True)
    hits = m.retrieve({**Q, "question": "Refeições de abril jantar arroz"})
    assert hits
    files_ok([h["path"] for h in hits])


@needs_data
@needs_wikis
def test_wiki_snapshot_no_leakage(llm):
    from bench.wiki.ingest import snapshot_dir

    snap = snapshot_dir("p01", Q["asked_at"])
    weeks = sorted(p.stem for p in (snap / "weeks").glob("*.md"))
    assert weeks and max(weeks) <= Q["asked_at"]
    rec = answer(get_method("wiki", load_run_config(), mock=True), Q, llm, "gen_prop")
    assert rec.error is None and rec.files_seen == ["wiki/index.md"]
    files_ok(rec.files_seen)


def test_parse_citations():
    text = "Foram 1.820 kcal.\nFontes: records/2026-03-10_meals.md, reference/taco/x.md."
    assert parse_citations(text) == ["records/2026-03-10_meals.md", "reference/taco/x.md"]
    assert parse_citations("sem fontes") == []
