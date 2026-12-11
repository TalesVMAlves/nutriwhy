"""Method registry. Every method exposes `.name` and `.answer(q, llm, meta) -> Result`."""

from __future__ import annotations

ALL = ["closed_book", "oracle", "rag_dense", "rag_hybrid", "cag", "grep", "wiki"]


def get_method(name: str, run_cfg: dict, mock: bool, **kw):
    if name == "closed_book":
        from bench.methods.closed_book import ClosedBook

        return ClosedBook(run_cfg, mock)
    if name == "oracle":
        from bench.methods.oracle import Oracle

        return Oracle(run_cfg, mock)
    if name in ("rag_dense", "rag_hybrid"):
        from bench.methods.rag import RAG

        return RAG(run_cfg, mock, hybrid=name == "rag_hybrid")
    if name == "cag":
        from bench.methods.cag import CAG

        return CAG(run_cfg, mock)
    if name == "grep":
        from bench.methods.grep_agent import GrepAgent

        return GrepAgent(run_cfg, mock)
    if name == "wiki":
        from bench.methods.wiki import WikiMethod

        return WikiMethod(run_cfg, mock, **kw)
    raise KeyError(name)
