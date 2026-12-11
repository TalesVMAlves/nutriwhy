"""Leakage tests: time (asked_at) and persona isolation for the tools every method uses."""

from bench.tools import Corpus, ToolBox
from tests.conftest import needs_data

ASKED = "2026-03-15"


@needs_data
def test_corpus_hides_future_records_and_other_personas():
    c = Corpus("p01", ASKED)
    assert c.records() and all(p[8:18] <= ASKED for p in c.records())
    assert not any("p02" in str(f) for f in c.files.values())
    assert not any("ledger" in str(f) or "questions" in str(f) for f in c.files.values())
    assert all("_pdf" not in p for p in c.files)


@needs_data
def test_toolbox_cannot_reach_future_or_other_persona():
    box = ToolBox(Corpus("p01", ASKED), max_calls=10, max_tokens_read=10_000)
    assert "2026-03-20" not in box.run("list_dir", {"path": "records"})
    assert "arquivo não encontrado" in box.run("read_file", {"path": "records/2026-04-20_meals.md"})
    assert "arquivo não encontrado" in box.run("read_file", {"path": "../p02/profile.md"})
    hits = box.run("grep", {"pattern": "Refeições de", "path": "records"})
    dates = [h.split("_")[0][-10:] for h in hits.splitlines() if h.startswith("records/")]
    assert dates and max(dates) <= ASKED


@needs_data
def test_toolbox_caps():
    box = ToolBox(Corpus("p01", ASKED), max_calls=2, max_tokens_read=50)
    out = box.run("read_file", {"path": "reference/guia/02_a_escolha_dos_alimentos.md"})
    assert "limite de leitura" in out and box.tokens_read == 50
    box.run("list_dir", {})
    assert box.exhausted
    assert "limite de chamadas" in box.run("list_dir", {})


@needs_data
def test_malformed_tool_calls_return_errors_not_exceptions():
    box = ToolBox(Corpus("p01", ASKED), max_calls=10, max_tokens_read=10_000)
    assert "argumentos inválidos" in box.run("grep", {"pattern": "x", "path": ["records"]})
    assert "argumentos inválidos" in box.run("read_file", {"path": "profile.md", "offset": "a"})
    assert "argumentos inválidos" in box.run("grep", {})
    assert "argumentos inválidos" in box.run("list_dir", {"path": None})
