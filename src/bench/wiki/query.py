"""Wiki query: index-first agent over the snapshot at asked_at, with raw-source fallback."""

from __future__ import annotations

from bench.harness import Result, run_agent
from bench.tools import Corpus
from bench.wiki.ingest import WIKIS, snapshot_dir

HINT = (
    "Comece lendo wiki/index.md e abra as páginas relevantes da wiki. As páginas resumem os "
    "registros do usuário e citam as fontes; abra records/ ou reference/ só para confirmar "
    "um detalhe ou quando a wiki não tiver a informação (ex.: calorias na TACO)."
)
HINT_NO_FALLBACK = "Comece lendo wiki/index.md e abra as páginas relevantes da wiki."


class WikiMethod:
    def __init__(self, run_cfg: dict, mock: bool, no_fallback: bool = False, wikis=WIKIS):
        self.caps, self.no_fallback, self.wikis = run_cfg["agent"], no_fallback, wikis
        self.name = "wiki_nofallback" if no_fallback else "wiki"

    def answer(self, q: dict, llm, meta: dict) -> Result:
        snap = snapshot_dir(q["pid"], q["asked_at"], wikis=self.wikis)
        corpus = Corpus(q["pid"], q["asked_at"], wiki_dir=snap)
        if self.no_fallback:
            corpus.files = {p: f for p, f in corpus.files.items() if p.startswith("wiki/")}
        hint = HINT_NO_FALLBACK if self.no_fallback else HINT
        return run_agent(llm, q["question"], q["asked_at"], corpus, self.caps, meta, hint)
