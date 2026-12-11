"""Shared answering harness: one entry point for every method."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from bench.config import CONFIG_DIR, stable_hash
from bench.llm import LLM, LLMError, Usage
from bench.tools import TOOL_SPECS, Corpus, ToolBox

SYSTEM_PROMPT = (CONFIG_DIR / "prompts" / "answer_system.md").read_text(encoding="utf-8")
PROMPT_HASH = stable_hash(SYSTEM_PROMPT)
FINAL_NUDGE = (
    "Limite de ferramentas atingido. Responda agora com o que encontrou, seguindo as regras."
)


@dataclass
class AnswerRecord:
    qid: str
    method: str
    generator: str
    rep: int
    answer: str
    citations: list[str]
    usage: dict[str, Any]
    files_seen: list[str] = field(default_factory=list)
    error: str | None = None
    model: str | None = None
    prompt_hash: str = PROMPT_HASH

    def to_json(self, **extra) -> str:
        return json.dumps({**asdict(self), **extra}, ensure_ascii=False)


@dataclass
class Result:
    """What a method returns before it is wrapped into an AnswerRecord."""

    text: str
    usage: Usage
    model: str
    tool_calls: int = 0
    tokens_read: int = 0
    files_seen: list[str] = field(default_factory=list)


def parse_citations(text: str) -> list[str]:
    m = re.search(r"^\s*Fontes?:\s*(.+)$", text, re.MULTILINE | re.IGNORECASE)
    if not m:
        return []
    return [c.strip().strip("`.") for c in re.split(r"[,;]", m.group(1)) if c.strip()]


def user_message(question: str, asked_at: str, context: str | None = None) -> str:
    """Files first, question last: identical file prefixes can be served from the provider's prompt cache (CAG shares the whole reference corpus across questions)."""
    msg = f"Data de hoje: {asked_at}\nPergunta: {question}"
    if context is not None:
        msg = f"Arquivos:\n{context}\n\n{msg}"
    return msg


def format_files(corpus: Corpus, paths: list[str]) -> str:
    return "\n\n".join(f"=== {p} ===\n{corpus.read(p).strip()}" for p in paths)


def add_usage(total: Usage, u: Usage) -> None:
    total.input_tokens += u.input_tokens
    total.output_tokens += u.output_tokens
    total.cached_tokens += u.cached_tokens
    total.latency_s += u.latency_s


def single_call(
    llm: LLM,
    question: str,
    asked_at: str,
    context: str | None,
    meta: dict,
    prefix: list[dict] | None = None,
) -> Result:
    """One model call. `prefix`: extra messages placed right after the system prompt (CAG puts the shared reference corpus there so it is an exact, cacheable prompt prefix)."""
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *(prefix or []),
        {"role": "user", "content": user_message(question, asked_at, context)},
    ]
    r = llm.complete(msgs, metadata=meta)
    return Result(r.text, r.usage, r.model)


def run_agent(
    llm: LLM, question: str, asked_at: str, corpus: Corpus, caps: dict, meta: dict, hint: str = ""
) -> Result:
    """Tool loop shared by Grep and Wiki: same tools, same caps, same final-answer rule."""
    box = ToolBox(corpus, caps["max_tool_calls"], caps["max_tokens_read"])
    content = user_message(question, asked_at) + (f"\n\n{hint}" if hint else "")
    msgs: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    total, model = Usage(), llm.model
    while True:
        tools = None if box.exhausted else TOOL_SPECS
        if tools is None:
            msgs.append({"role": "user", "content": FINAL_NUDGE})
        r = llm.complete(msgs, tools=tools, metadata={**meta, "turn": box.calls})
        add_usage(total, r.usage)
        model = r.model
        if not r.tool_calls or tools is None:
            return Result(r.text, total, model, box.calls, box.tokens_read, box.files_seen)
        msgs.append(
            {
                "role": "assistant",
                "content": r.text or None,
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": json.dumps(c["arguments"], ensure_ascii=False)
                            if not isinstance(c["arguments"], str)
                            else c["arguments"],
                        },
                    }
                    for c in r.tool_calls
                ],
            }
        )
        for c in r.tool_calls:
            args = c["arguments"] if isinstance(c["arguments"], dict) else {}
            out = box.run(c["name"], args)
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out})


def answer(method, q: dict, llm: LLM, generator: str, rep: int = 0) -> AnswerRecord:
    """Run one method on one question; never raises for model errors (recorded instead)."""
    meta = {
        "method": method.name,
        "qid": q["qid"],
        "pid": q["pid"],
        "rep": rep,
        "generator": generator,
    }
    start = time.perf_counter()
    try:
        res = method.answer(q, llm, meta)
        error = None
    except LLMError as e:
        res = Result("", Usage(), llm.model)
        error = f"{type(e).__name__}: {e}"
    usage = {
        **asdict(res.usage),
        "tool_calls": res.tool_calls,
        "tokens_read": res.tokens_read,
        "wall_s": round(time.perf_counter() - start, 3),
    }
    return AnswerRecord(
        qid=q["qid"],
        method=method.name,
        generator=generator,
        rep=rep,
        answer=res.text,
        citations=parse_citations(res.text),
        usage=usage,
        files_seen=res.files_seen,
        error=error,
        model=res.model,
    )


def load_questions(split: str, data_dir: Path | None = None) -> list[dict]:
    from bench.config import ROOT

    path = (data_dir or ROOT / "data") / "questions" / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
