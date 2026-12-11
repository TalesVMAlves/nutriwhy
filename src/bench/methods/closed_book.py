"""Closed-book: question + static profile only."""

from bench.harness import Result, format_files, single_call
from bench.tools import Corpus


class ClosedBook:
    name = "closed_book"

    def __init__(self, run_cfg: dict, mock: bool):
        self.cfg = run_cfg

    def answer(self, q: dict, llm, meta: dict) -> Result:
        corpus = Corpus(q["pid"], q["asked_at"], include_records=False)
        res = single_call(
            llm, q["question"], q["asked_at"], format_files(corpus, ["profile.md"]), meta
        )
        res.files_seen = ["profile.md"]
        return res
