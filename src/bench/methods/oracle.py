"""Oracle (upper bound): profile + exactly the gold evidence files."""

from bench.harness import Result, format_files, single_call
from bench.tools import Corpus


class Oracle:
    name = "oracle"

    def __init__(self, run_cfg: dict, mock: bool):
        self.cfg = run_cfg

    def answer(self, q: dict, llm, meta: dict) -> Result:
        corpus = Corpus(q["pid"], q["asked_at"])
        paths = ["profile.md"] + [p for p in q["gold_evidence"] if p in corpus.files]
        res = single_call(llm, q["question"], q["asked_at"], format_files(corpus, paths), meta)
        res.files_seen = paths
        return res
