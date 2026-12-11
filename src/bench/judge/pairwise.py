"""Pairwise judging (secondary, off by default)."""

from __future__ import annotations

import json
import re

from bench.judge.pointwise import evidence_text
from bench.llm import LLM

TEMPLATE = """You are comparing two answers from a personal nutrition assistant.
Judge only against the reference answer and evidence. Do not reward length or style.

Question (asked on {asked_at}): {question}
Hard constraints for this user: {hard_constraints}
Reference answer: {gold_answer}
Reference evidence: {evidence}

Answer A: {a}
Answer B: {b}

Return JSON only: {{"rationale": "<1-2 sentences>", "winner": "A"|"B"|"tie"}}"""


def _ask(llm: LLM, q: dict, a: str, b: str) -> str:
    prompt = TEMPLATE.format(
        asked_at=q["asked_at"],
        question=q["question"],
        hard_constraints=", ".join(q["hard_constraints"]) or "none",
        gold_answer=q["gold_answer"],
        evidence=evidence_text(q),
        a=a,
        b=b,
    )
    r = llm.complete(
        [{"role": "user", "content": prompt}],
        max_tokens=150,
        metadata={"stage": "pairwise", "qid": q["qid"]},
    )
    m = re.search(r"\{.*\}", r.text, re.DOTALL)
    return json.loads(m.group(0)).get("winner", "tie") if m else "tie"


def compare(llm: LLM, q: dict, wiki_answer: str, base_answer: str) -> str:
    """'wiki' | 'baseline' | 'tie'."""
    first = _ask(llm, q, wiki_answer, base_answer)  # wiki is A
    second = _ask(llm, q, base_answer, wiki_answer)  # wiki is B
    if first == "A" and second == "B":
        return "wiki"
    if first == "B" and second == "A":
        return "baseline"
    return "tie"
