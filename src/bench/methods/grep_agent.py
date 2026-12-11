"""Grep agent: raw files through grep / read_file / list_dir, capped (run.yaml: agent)."""

from bench.harness import Result, run_agent
from bench.tools import Corpus

HINT = (
    "Use as ferramentas para encontrar a informação nos arquivos: profile.md, records/ "
    "(registros datados) e reference/ (materiais de referência)."
)


class GrepAgent:
    name = "grep"

    def __init__(self, run_cfg: dict, mock: bool):
        self.caps = run_cfg["agent"]

    def answer(self, q: dict, llm, meta: dict) -> Result:
        corpus = Corpus(q["pid"], q["asked_at"])
        return run_agent(llm, q["question"], q["asked_at"], corpus, self.caps, meta, HINT)
