"""LiteLLM wrapper with mock mode, retries and per-call usage logging."""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench.config import (
    config_hash,
    git_commit,
    load_models_config,
    load_run_config,
    model_entry,
    stable_hash,
)

Messages = list[dict[str, Any]]
# A mock responder gets (messages, tools) and returns either the answer text or a dict
# {"text": str, "tool_calls": [{"id", "name", "arguments"}]} to script agent loops.
MockResponder = Callable[[Messages, list[dict[str, Any]] | None], str | dict[str, Any]]


class LLMError(RuntimeError):
    """Raised when a call fails permanently (non-transient error or retries exhausted)."""


class ContextOverflowError(LLMError):
    """Prompt does not fit the model's context window, or was silently truncated."""


class BudgetExceededError(LLMError):
    """The cumulative spend cap (run.yaml: budget_usd) was reached. Never retried."""


class SpendTracker:
    """Cumulative USD spend, persisted to a JSON file shared by every tracker and process."""

    _thread_lock = threading.Lock()

    def __init__(self, path: Path, budget_usd: float):
        self.path, self.budget = Path(path), float(budget_usd)

    @classmethod
    def from_config(cls, run_cfg: dict[str, Any]) -> SpendTracker:
        return cls(Path(run_cfg["paths"]["logs"]) / "spend.json", run_cfg.get("budget_usd", 0.0))

    @property
    def spent(self) -> float:
        return json.loads(self.path.read_text())["spent_usd"] if self.path.exists() else 0.0

    def check(self) -> None:
        if self.spent >= self.budget:
            raise BudgetExceededError(f"spend cap reached: ${self.spent:.4f} >= ${self.budget}")

    def add(self, usd: float) -> None:
        if usd <= 0:
            return
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock, open(self.path.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            total = self.spent + usd
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"spent_usd": round(total, 6)}))
            tmp.replace(self.path)


class TokenRateLimiter:
    """Keeps estimated input tokens per rolling minute under a provider's TPM limit."""

    _registry: dict[str, TokenRateLimiter] = {}
    _registry_lock = threading.Lock()

    def __init__(self, tpm: float, clock=time.monotonic, sleep=time.sleep):
        self.tpm, self.clock, self.sleep = tpm, clock, sleep
        self.window: list[tuple[float, int]] = []
        self.lock = threading.Lock()

    @classmethod
    def for_model(cls, model: str, tpm: float) -> TokenRateLimiter:
        with cls._registry_lock:
            return cls._registry.setdefault(model, cls(tpm))

    def acquire(self, tokens: int) -> float:
        """Block until `tokens` fit in the rolling 60 s window; returns seconds waited."""
        waited = 0.0
        while True:
            with self.lock:
                now = self.clock()
                self.window = [(t, n) for t, n in self.window if now - t < 60]
                used = sum(n for _, n in self.window)
                if not self.window or used + tokens <= self.tpm:
                    self.window.append((now, tokens))
                    return waited
                wait = 60 - (now - self.window[0][0]) + 0.05
            self.sleep(wait)
            waited += wait


def cost_usd(entry: dict[str, Any], usage: Usage) -> float:
    """List-price cost from models.yaml (USD per 1M tokens)."""
    uncached = max(usage.input_tokens - usage.cached_tokens, 0)
    cached_price = entry.get("price_cached")
    if cached_price is None:
        cached_price = entry.get("price_in") or 0.0
    return (
        uncached * (entry.get("price_in") or 0.0)
        + usage.cached_tokens * cached_price
        + usage.output_tokens * (entry.get("price_out") or 0.0)
    ) / 1e6


# Prompt must keep this share of its estimated size, else we assume silent truncation.
TRUNCATION_RATIO = 0.7
# Safety factor on the chars/4 estimate before a call (Portuguese tokenizes denser).
ESTIMATE_MARGIN = 1.25


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    latency_s: float = 0.0


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: Usage
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) used only in mock mode."""
    return math.ceil(len(text) / 4) if text else 0


def default_mock_responder(messages: Messages, tools: list[dict[str, Any]] | None) -> str:
    return f"[mock] resposta {stable_hash(messages, 8)}"


def _transient_errors() -> tuple[type[BaseException], ...]:
    import litellm

    return (
        litellm.RateLimitError,
        litellm.APIConnectionError,
        litellm.Timeout,
        litellm.InternalServerError,
        litellm.ServiceUnavailableError,
    )


def _messages_text(messages: Messages) -> str:
    parts = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif content is not None:
            parts.append(json.dumps(content, ensure_ascii=False))
    return "\n".join(parts)


def _cached_tokens(usage: Any) -> int:
    """Cached prompt tokens across providers (OpenAI-style details or Anthropic field)."""
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None) if details is not None else None
    if cached is None:
        cached = getattr(usage, "cache_read_input_tokens", None)
    return int(cached or 0)


def _parse_tool_calls(message: Any) -> list[dict[str, Any]]:
    calls = getattr(message, "tool_calls", None) or []
    out = []
    for c in calls:
        args = c.function.arguments
        # On bad JSON keep the raw string; the agent loop decides how to handle it.
        if isinstance(args, str):
            with contextlib.suppress(json.JSONDecodeError):
                args = json.loads(args)
        out.append({"id": c.id, "name": c.function.name, "arguments": args})
    return out


class LLM:
    """One model, addressed by its key in config/models.yaml (e.g. 'gen_open')."""

    def __init__(
        self,
        model_key: str,
        *,
        mock: bool = True,
        log_path: Path | str | None = None,
        run_cfg: dict[str, Any] | None = None,
        models_cfg: dict[str, Any] | None = None,
        mock_responder: MockResponder | None = None,
        completion_fn: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        spend: SpendTracker | None = None,
    ):
        self.run_cfg = run_cfg if run_cfg is not None else load_run_config()
        self.models_cfg = models_cfg if models_cfg is not None else load_models_config()
        self.model_key = model_key
        self.mock = mock
        self.entry = model_entry(self.models_cfg, "mock" if mock else model_key)
        if mock:  # simulate the real model's context window so overflow paths are tested
            with contextlib.suppress(KeyError):
                real_ctx = model_entry(self.models_cfg, model_key).get("max_context")
                if real_ctx:
                    self.entry = {**self.entry, "max_context": real_ctx}
        self.model = self.entry.get("model")
        if not self.model:
            raise LLMError(
                f"model {model_key!r} has no `model` set in config/models.yaml "
                "(model choice is a human decision; use --mock for development)"
            )
        if log_path is None:
            log_path = Path(self.run_cfg["paths"]["logs"]) / "llm_calls.jsonl"
        self.log_path = Path(log_path)
        self.mock_responder = mock_responder or default_mock_responder
        self._completion_fn = completion_fn
        self._sleep = sleep
        self._config_hash = config_hash(self.run_cfg, self.models_cfg)
        self.spend = spend if spend is not None else SpendTracker.from_config(self.run_cfg)

    def complete(
        self,
        messages: Messages,
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> LLMResponse:
        decoding = self.run_cfg["decoding"]
        max_tokens = max_tokens or decoding["max_output_tokens"]
        temperature = decoding["temperature"]
        prompt_hash = stable_hash({"messages": messages, "tools": tools})

        attempts = 0
        error: str | None = None
        response: LLMResponse | None = None
        try:
            self._check_context(messages, tools, max_tokens)
            if not self.mock:
                self.spend.check()
            response, attempts = self._call_with_retries(
                messages, tools, max_tokens, temperature, extra or {}
            )
            self.spend.add(cost_usd(self.entry, response.usage))
        except LLMError as e:
            error = str(e)
            attempts = getattr(e, "attempts", attempts)
            raise
        finally:
            self._log(
                prompt_hash=prompt_hash,
                temperature=temperature,
                max_tokens=max_tokens,
                attempts=attempts,
                response=response,
                error=error,
                metadata=metadata or {},
            )
        return response

    def _check_context(self, messages, tools, max_tokens) -> None:
        estimate = estimate_tokens(_messages_text(messages) + json.dumps(tools or []))
        max_context = self.entry.get("max_context")
        if max_context and estimate * ESTIMATE_MARGIN + max_tokens > max_context:
            err = ContextOverflowError(
                f"~{estimate} prompt tokens + {max_tokens} output exceed {max_context} context"
            )
            err.attempts = 0
            raise err

    def _call_with_retries(self, messages, tools, max_tokens, temperature, extra):
        llm_cfg = self.run_cfg["llm"]
        max_retries = llm_cfg["max_retries"]
        transient = () if self.mock else _transient_errors()
        attempt = 0
        while True:
            attempt += 1
            try:
                if self.mock:
                    return self._mock_call(messages, tools), attempt
                return self._real_call(messages, tools, max_tokens, temperature, extra), attempt
            except LLMError as e:
                e.attempts = attempt
                raise
            except transient as e:
                if attempt > max_retries:
                    err = LLMError(f"retries exhausted after {attempt} attempts: {e!r}")
                    err.attempts = attempt
                    raise err from e
                backoff = llm_cfg["retry_backoff_s"] * 2 ** (attempt - 1)
                self._sleep(min(backoff, llm_cfg.get("retry_max_backoff_s", 60)))
            except Exception as e:
                err = LLMError(f"non-transient error: {e!r}")
                err.attempts = attempt
                raise err from e

    def _mock_call(self, messages, tools) -> LLMResponse:
        start = time.perf_counter()
        out = self.mock_responder(messages, tools)
        if isinstance(out, str):
            out = {"text": out}
        text = out.get("text") or ""
        tool_calls = out.get("tool_calls") or []
        out_text = text + json.dumps(tool_calls) if tool_calls else text
        usage = Usage(
            input_tokens=estimate_tokens(_messages_text(messages)),
            output_tokens=estimate_tokens(out_text),
            cached_tokens=int(out.get("cached_tokens", 0)),
            latency_s=time.perf_counter() - start,
        )
        return LLMResponse(
            text=text,
            model=self.model,
            usage=usage,
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else "stop",
        )

    def _real_call(self, messages, tools, max_tokens, temperature, extra) -> LLMResponse:
        completion = self._completion_fn
        if completion is None:
            import litellm
            from dotenv import load_dotenv

            load_dotenv()
            litellm.suppress_debug_info = True  # errors are logged by us, once per call
            completion = litellm.completion
        estimate = estimate_tokens(_messages_text(messages) + json.dumps(tools or []))
        if self.entry.get("tpm"):  # provider tokens-per-minute limit, with a safety margin
            TokenRateLimiter.for_model(self.model, 0.85 * self.entry["tpm"]).acquire(estimate)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": self.run_cfg["llm"]["timeout_s"],
            # Provider-specific settings from models.yaml (e.g. Ollama num_ctx, think).
            **(self.entry.get("params") or {}),
        }
        kwargs.update(extra)
        if tools:
            kwargs["tools"] = tools
        start = time.perf_counter()
        resp = completion(**kwargs)
        latency = time.perf_counter() - start
        choice = resp.choices[0]
        usage = resp.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        # Ollama drops tokens beyond num_ctx without an error; providers that raise
        # on overflow don't need this check.
        if self.model.startswith("ollama") and prompt_tokens < TRUNCATION_RATIO * estimate:
            raise ContextOverflowError(
                f"prompt silently truncated: {prompt_tokens} tokens counted, ~{estimate} expected"
            )
        return LLMResponse(
            text=choice.message.content or "",
            model=getattr(resp, "model", None) or self.model,
            usage=Usage(
                input_tokens=prompt_tokens,
                output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                cached_tokens=_cached_tokens(usage),
                latency_s=latency,
            ),
            tool_calls=_parse_tool_calls(choice.message),
            finish_reason=getattr(choice, "finish_reason", None),
        )

    def _log(self, *, prompt_hash, temperature, max_tokens, attempts, response, error, metadata):
        row = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "model_key": self.model_key,
            "model": response.model if response else self.model,
            "mock": self.mock,
            "prompt_hash": prompt_hash,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "attempts": attempts,
            "usage": asdict(response.usage) if response else asdict(Usage()),
            "cost_usd": round(cost_usd(self.entry, response.usage), 8) if response else 0.0,
            "tool_calls": [c["name"] for c in response.tool_calls] if response else [],
            "finish_reason": response.finish_reason if response else None,
            "error": error,
            "git_commit": git_commit(),
            "config_hash": self._config_hash,
            "metadata": metadata,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class Embedder:
    """Embedding calls with the same mock / logging / spend rules as `LLM`."""

    def __init__(
        self,
        *,
        mock: bool = True,
        run_cfg: dict[str, Any] | None = None,
        models_cfg: dict[str, Any] | None = None,
        log_path: Path | str | None = None,
        spend: SpendTracker | None = None,
        dim: int = 256,
    ):
        self.run_cfg = run_cfg if run_cfg is not None else load_run_config()
        models_cfg = models_cfg if models_cfg is not None else load_models_config()
        self.entry = models_cfg["embedding"]
        self.mock, self.mock_dim = mock, dim
        self.model = "mock/hash-embed" if mock else self.entry["model"]
        self.log_path = Path(log_path or Path(self.run_cfg["paths"]["logs"]) / "llm_calls.jsonl")
        self.spend = spend if spend is not None else SpendTracker.from_config(self.run_cfg)

    def _mock_vec(self, text: str) -> list[float]:
        """Deterministic bag-of-words hashing vector (lexical similarity only)."""
        import hashlib
        import re

        vec = [0.0] * self.mock_dim
        for w in re.findall(r"\w+", text.lower()):
            vec[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.mock_dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str], metadata: dict[str, Any] | None = None) -> list[list[float]]:
        start = time.perf_counter()
        tokens = sum(estimate_tokens(t) for t in texts)
        if self.mock:
            vecs = [self._mock_vec(t) for t in texts]
        else:
            import litellm
            from dotenv import load_dotenv

            load_dotenv()
            self.spend.check()
            vecs = []
            for i in range(0, len(texts), 256):
                resp = litellm.embedding(model=self.model, input=texts[i : i + 256])
                vecs += [d["embedding"] for d in resp.data]
                tokens_used = getattr(resp.usage, "prompt_tokens", None)
                if tokens_used:
                    tokens = tokens_used if i == 0 else tokens + tokens_used
        usage = Usage(input_tokens=tokens, latency_s=time.perf_counter() - start)
        cost = 0.0 if self.mock else usage.input_tokens * (self.entry.get("price_in") or 0) / 1e6
        self.spend.add(cost)
        row = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "model_key": "embedding",
            "model": self.model,
            "mock": self.mock,
            "n_texts": len(texts),
            "usage": asdict(usage),
            "cost_usd": round(cost, 8),
            "git_commit": git_commit(),
            "metadata": metadata or {},
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return vecs
