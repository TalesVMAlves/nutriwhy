"""CAG: whole corpus up to asked_at in context, never truncated."""

from __future__ import annotations

import contextlib
import threading

from bench.harness import SYSTEM_PROMPT, Result, format_files, single_call
from bench.llm import LLMError
from bench.tools import Corpus

_BUILT: set[str] = set()
_LOCK = threading.Lock()


def reference_message(corpus: Corpus) -> dict:
    return {
        "role": "user",
        "content": "Arquivos de referência:\n" + format_files(corpus, corpus.reference()),
    }


class CAG:
    name = "cag"

    def __init__(self, run_cfg: dict, mock: bool):
        self.cfg = run_cfg

    def build_cache(self, llm, ref: dict) -> None:
        with _LOCK:
            if llm.model in _BUILT or llm.mock or llm.model.startswith("ollama"):
                return
            # a failure here is not fatal: the per-question call records any real error
            with contextlib.suppress(LLMError):
                llm.complete(
                    [{"role": "system", "content": SYSTEM_PROMPT}, ref],
                    max_tokens=5,
                    metadata={"stage": "cag_cache_build", "method": self.name},
                )
            _BUILT.add(llm.model)

    def answer(self, q: dict, llm, meta: dict) -> Result:
        corpus = Corpus(q["pid"], q["asked_at"])
        ref = reference_message(corpus)
        self.build_cache(llm, ref)
        own = ["profile.md"] + corpus.records()  # records sorted by date
        res = single_call(
            llm, q["question"], q["asked_at"], format_files(corpus, own), meta, prefix=[ref]
        )
        res.files_seen = corpus.reference() + own
        return res
