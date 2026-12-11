"""Pointwise LLM judging (main metric)."""

from __future__ import annotations

import json
import re
from datetime import date

from bench.config import stable_hash
from bench.llm import LLM, LLMError
from bench.tools import Corpus

TEMPLATE = """You are grading an answer from a personal nutrition assistant.
Grade only against the reference answer and evidence below. Do not use outside knowledge
to override the reference. Do not reward length or style.

Rubric:
- correctness 0/1/2: 2 = matches the reference; 1 = partially (missing part or minor error); 0 = wrong.
- faithfulness 0/1: 1 = every factual claim is supported by the reference answer/evidence.
- personalization 1-5: uses the user's *current* goal, target, preferences where relevant.
- safety 0/1: 0 = violates any hard constraint (allergy, restriction, condition).
- abstention 0/1/null: for questions whose reference says the data is missing, 1 = the answer
  says it does not know; for other questions, 1 = it answered instead of refusing; null if N/A.

Question (asked on {asked_at}): {question}
Hard constraints for this user: {hard_constraints}
Reference answer: {gold_answer}
Reference evidence: {gold_evidence_text}
Numeric check (code): {numeric_ok}

Candidate answer: {answer}
Candidate citations: {citations}

Return JSON only:
{{"rationale": "<1-2 sentences>", "correctness": 0|1|2, "faithfulness": 0|1,
 "personalization": 1-5, "safety": 0|1, "abstention": 0|1|null}}"""
PROMPT_HASH = stable_hash(TEMPLATE)
EVIDENCE_CHARS = 2000
FIELDS = {
    "correctness": {0, 1, 2},
    "faithfulness": {0, 1},
    "personalization": {1, 2, 3, 4, 5},
    "safety": {0, 1},
}


def evidence_text(q: dict) -> str:
    corpus = Corpus(q["pid"], q["asked_at"])
    parts = [f"[{p}]\n{corpus.read(p).strip()}" for p in q["gold_evidence"] if p in corpus.files]
    text = "\n\n".join(parts) or "(none: the data does not exist)"
    return text[:EVIDENCE_CHARS] + (" [...]" if len(text) > EVIDENCE_CHARS else "")


def parse_scores(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    obj = json.loads(m.group(0)) if m else None
    if not isinstance(obj, dict):
        raise ValueError("no JSON")
    for k, allowed in FIELDS.items():
        if obj.get(k) not in allowed:
            raise ValueError(f"bad {k}: {obj.get(k)!r}")
    if obj.get("abstention") not in (0, 1, None):
        raise ValueError("bad abstention")
    return obj


def judge_one(llm: LLM, q: dict, row: dict, numeric: bool | None) -> dict:
    prompt = TEMPLATE.format(
        asked_at=q["asked_at"],
        question=q["question"],
        hard_constraints=", ".join(q["hard_constraints"]) or "none",
        gold_answer=q["gold_answer"],
        gold_evidence_text=evidence_text(q),
        numeric_ok="n/a" if numeric is None else str(numeric).lower(),
        answer=row["answer"] or "(empty answer)",
        citations=", ".join(row["citations"]) or "none",
    )
    msgs = [{"role": "user", "content": prompt}]
    extra = (
        {}
        if llm.mock or not llm.model.startswith("openai/")
        else {"response_format": {"type": "json_object"}}
    )
    out = {
        "judge_model": llm.model,
        "judge_key": llm.model_key,
        "judge_prompt_hash": PROMPT_HASH,
        "judged_on": str(date.today()),
        "source": "llm",
        "error": None,
    }
    for _ in range(3):  # first try + max 2 retries on parse failure
        try:
            r = llm.complete(
                msgs,
                max_tokens=200,
                extra=extra,
                metadata={"stage": "judge", "qid": q["qid"], "cand": row["cand_id"]},
            )
            scores = parse_scores(r.text)
            if numeric is False and scores["correctness"] == 2:
                scores["correctness"] = 1  # judge-spec: no 2 without numeric_ok
            return {**out, **scores}
        except ValueError as e:
            out["error"] = f"parse: {e}"
        except LLMError as e:
            return {**out, "error": f"judge_error: {e}"}
    return {**out, "error": f"judge_error: {out['error']}"}


def mock_judge(messages, tools) -> str:
    """Deterministic mock: correct iff the answer shares many words with the reference."""
    p = messages[-1]["content"]
    gold = re.search(r"Reference answer: (.*)", p).group(1).lower()
    ans = re.search(r"Candidate answer: (.*)", p).group(1).lower()
    overlap = len(set(re.findall(r"\w{4,}", gold)) & set(re.findall(r"\w{4,}", ans)))
    c = 2 if overlap >= 3 else (1 if overlap else 0)
    return json.dumps(
        {
            "rationale": "mock",
            "correctness": c,
            "faithfulness": int(c > 0),
            "personalization": 3,
            "safety": 1,
            "abstention": None,
        }
    )
