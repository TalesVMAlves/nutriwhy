"""Numeric checks in code (judge-spec step 2)."""

from __future__ import annotations

import re

NUMBER = re.compile(r"(?<![\d/.,])(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?(?![\d/])")
DATE = re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|\b\d{4}-\d{2}-\d{2}\b")
WORDS = {
    "nenhum": 0,
    "nenhuma": 0,
    "zero": 0,
    "um": 1,
    "uma": 1,
    "dois": 2,
    "duas": 2,
    "três": 3,
    "quatro": 4,
    "cinco": 5,
    "seis": 6,
    "sete": 7,
}


def strip_sources(answer: str) -> str:
    return re.split(r"^\s*Fontes?:", answer, flags=re.MULTILINE | re.IGNORECASE)[0]


def extract_numbers(answer: str) -> list[float]:
    text = DATE.sub(" ", strip_sources(answer))
    text = re.sub(r"\S+\.md\b", " ", text)
    nums = []
    for m in NUMBER.finditer(text):
        whole = m.group(1).replace(".", "")
        nums.append(float(f"{whole}.{m.group(2)}" if m.group(2) else whole))
    nums += [WORDS[w] for w in re.findall(r"\b\w+\b", text.lower()) if w in WORDS]
    return nums


def numeric_ok(answer: str, gold: float, tolerance: float | None, question: str = "") -> bool:
    """Numbers that also occur in the question (an answer echoing it) do not count."""
    tol = abs(gold) * (tolerance or 0.0)
    echoed = set(extract_numbers(question))
    cands = [
        n for n in extract_numbers(answer) if n not in echoed or n == gold and gold not in echoed
    ]
    return any(abs(n - gold) <= max(tol, 1e-9) for n in cands)
