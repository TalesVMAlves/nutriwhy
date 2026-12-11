import json
from types import SimpleNamespace

import litellm
import pytest

from bench.config import load_models_config, load_run_config
from bench.llm import LLM, ContextOverflowError, LLMError

MSGS = [
    {"role": "system", "content": "Você é um assistente."},
    {"role": "user", "content": "Quantas kcal comi ontem?"},
]


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "calls.jsonl"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def real_models_cfg():
    cfg = load_models_config()
    cfg["generators"]["gen_open"] = {**cfg["generators"]["gen_open"], "model": "fake/model-1"}
    return cfg


def fake_response(text="ok", tool_calls=None, cached_style="openai"):
    if cached_style == "openai":
        usage = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=7,
            prompt_tokens_details=SimpleNamespace(cached_tokens=60),
        )
    else:
        usage = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=7,
            prompt_tokens_details=None,
            cache_read_input_tokens=40,
        )
    message = SimpleNamespace(content=text, tool_calls=tool_calls)
    return SimpleNamespace(
        model="fake/model-1",
        usage=usage,
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
    )


def test_mock_is_deterministic_and_logged(log_path):
    llm = LLM("gen_open", mock=True, log_path=log_path)
    a = llm.complete(MSGS, metadata={"method": "rag_dense", "qid": "q0001"})
    b = llm.complete(MSGS)
    assert a.text == b.text and a.text.startswith("[mock]")
    assert a.usage.input_tokens > 0 and a.usage.output_tokens > 0
    logged = rows(log_path)
    assert len(logged) == 2
    row = logged[0]
    assert row["model"] == "mock/echo-v1" and row["model_key"] == "gen_open" and row["mock"]
    assert row["temperature"] == 0 and row["attempts"] == 1 and row["error"] is None
    assert row["metadata"] == {"method": "rag_dense", "qid": "q0001"}
    for key in ("prompt_hash", "config_hash", "git_commit", "ts"):
        assert row[key]
    assert set(row["usage"]) == {"input_tokens", "output_tokens", "cached_tokens", "latency_s"}


def test_mock_responder_can_script_tool_calls(log_path):
    def responder(messages, tools):
        assert tools and tools[0]["function"]["name"] == "grep"
        return {
            "text": "",
            "tool_calls": [{"id": "c1", "name": "grep", "arguments": {"pattern": "amendoim"}}],
        }

    tools = [{"type": "function", "function": {"name": "grep", "parameters": {}}}]
    llm = LLM("gen_open", mock=True, log_path=log_path, mock_responder=responder)
    r = llm.complete(MSGS, tools=tools)
    assert r.tool_calls[0]["name"] == "grep" and r.finish_reason == "tool_calls"
    assert rows(log_path)[0]["tool_calls"] == ["grep"]


def test_real_mode_refuses_unset_model(log_path):
    cfg = load_models_config()
    cfg["generators"]["gen_prop"] = {**cfg["generators"]["gen_prop"], "model": None}
    with pytest.raises(LLMError, match="human decision"):
        LLM("gen_prop", mock=False, log_path=log_path, models_cfg=cfg)


@pytest.mark.parametrize("style,cached", [("openai", 60), ("anthropic", 40)])
def test_real_call_parses_usage_and_tool_calls(log_path, style, cached):
    seen = {}
    tc = [
        SimpleNamespace(
            id="c1",
            function=SimpleNamespace(
                name="read_file", arguments='{"path": "records/2026-03-02_meals.md"}'
            ),
        )
    ]

    def completion(**kwargs):
        seen.update(kwargs)
        return fake_response(tool_calls=tc, cached_style=style)

    llm = LLM(
        "gen_open",
        mock=False,
        log_path=log_path,
        models_cfg=real_models_cfg(),
        completion_fn=completion,
    )
    r = llm.complete(MSGS, max_tokens=50)
    assert seen["temperature"] == 0 and seen["max_tokens"] == 50
    assert seen["model"] == "fake/model-1"
    assert r.usage.input_tokens == 100 and r.usage.output_tokens == 7
    assert r.usage.cached_tokens == cached
    assert r.tool_calls == [
        {"id": "c1", "name": "read_file", "arguments": {"path": "records/2026-03-02_meals.md"}}
    ]
    assert rows(log_path)[0]["usage"]["cached_tokens"] == cached


def test_transient_errors_are_retried_with_backoff(log_path):
    calls, sleeps = [], []

    def completion(**kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise litellm.RateLimitError("slow down", llm_provider="fake", model="m")
        return fake_response()

    llm = LLM(
        "gen_open",
        mock=False,
        log_path=log_path,
        models_cfg=real_models_cfg(),
        completion_fn=completion,
        sleep=sleeps.append,
    )
    assert llm.complete(MSGS).text == "ok"
    assert sleeps == [2.0, 4.0]
    assert rows(log_path)[0]["attempts"] == 3


def test_retries_exhausted_raises_and_logs_error(log_path):
    def completion(**kwargs):
        raise litellm.APIConnectionError("down", llm_provider="fake", model="m")

    run_cfg = load_run_config()
    llm = LLM(
        "gen_open",
        mock=False,
        log_path=log_path,
        models_cfg=real_models_cfg(),
        run_cfg=run_cfg,
        completion_fn=completion,
        sleep=lambda s: None,
    )
    with pytest.raises(LLMError, match="retries exhausted"):
        llm.complete(MSGS)
    row = rows(log_path)[0]
    assert row["attempts"] == run_cfg["llm"]["max_retries"] + 1
    assert "retries exhausted" in row["error"]


def test_non_transient_error_is_not_retried(log_path):
    calls = []

    def completion(**kwargs):
        calls.append(1)
        raise litellm.AuthenticationError("bad key", llm_provider="fake", model="m")

    llm = LLM(
        "gen_open",
        mock=False,
        log_path=log_path,
        models_cfg=real_models_cfg(),
        completion_fn=completion,
        sleep=lambda s: pytest.fail("should not sleep"),
    )
    with pytest.raises(LLMError, match="non-transient"):
        llm.complete(MSGS)
    assert len(calls) == 1
    assert rows(log_path)[0]["attempts"] == 1


def ollama_models_cfg(max_context=1000):
    cfg = load_models_config()
    cfg["generators"]["gen_open"] = {
        "model": "ollama_chat/fake",
        "max_context": max_context,
        "params": {"num_ctx": max_context, "think": False},
    }
    return cfg


def test_model_params_are_passed_to_provider(log_path):
    seen = {}

    def completion(**kwargs):
        seen.update(kwargs)
        return fake_response()

    llm = LLM(
        "gen_open",
        mock=False,
        log_path=log_path,
        models_cfg=ollama_models_cfg(),
        completion_fn=completion,
    )
    llm.complete(MSGS, max_tokens=50)
    assert seen["num_ctx"] == 1000 and seen["think"] is False


def test_prompt_over_context_fails_before_calling(log_path):
    llm = LLM(
        "gen_open",
        mock=False,
        log_path=log_path,
        models_cfg=ollama_models_cfg(),
        completion_fn=lambda **kw: pytest.fail("provider must not be called"),
    )
    big = [{"role": "user", "content": "palavra " * 2000}]
    with pytest.raises(ContextOverflowError):
        llm.complete(big, max_tokens=50)
    assert "exceed" in rows(log_path)[0]["error"]


def test_silent_truncation_is_detected_and_not_retried(log_path):
    calls = []

    def completion(**kwargs):
        calls.append(1)
        return fake_response()  # reports 100 prompt tokens for a much larger prompt

    llm = LLM(
        "gen_open",
        mock=False,
        log_path=log_path,
        models_cfg=ollama_models_cfg(max_context=100_000),
        completion_fn=completion,
    )
    with pytest.raises(ContextOverflowError, match="truncated"):
        llm.complete([{"role": "user", "content": "palavra " * 2000}], max_tokens=50)
    assert len(calls) == 1


def test_spend_cap_blocks_real_calls_and_persists(tmp_path):
    from bench.llm import BudgetExceededError, SpendTracker

    spend = SpendTracker(tmp_path / "spend.json", budget_usd=0.001)
    cfg = real_models_cfg()
    cfg["generators"]["gen_open"].update(price_in=10.0, price_out=10.0, price_cached=1.0)
    llm = LLM(
        "gen_open",
        mock=False,
        log_path=tmp_path / "c.jsonl",
        models_cfg=cfg,
        completion_fn=lambda **kw: fake_response(),
        spend=spend,
    )
    llm.complete(MSGS)  # 40 uncached in, 60 cached, 7 out -> $0.00053
    assert spend.spent == pytest.approx((40 * 10 + 60 * 1 + 7 * 10) / 1e6)
    llm.complete(MSGS)
    with pytest.raises(BudgetExceededError):
        llm.complete(MSGS)
    assert SpendTracker(tmp_path / "spend.json", 1).spent == pytest.approx(spend.spent)


def test_mock_embedder_is_deterministic(tmp_path):
    from bench.llm import Embedder

    emb = Embedder(mock=True, log_path=tmp_path / "e.jsonl")
    a, b = emb.embed(["arroz e feijão", "arroz e feijão"])
    assert a == b and abs(sum(x * x for x in a) - 1) < 1e-9


def test_two_trackers_on_one_file_do_not_overwrite(tmp_path):
    from bench.llm import SpendTracker

    a = SpendTracker(tmp_path / "spend.json", 10)
    b = SpendTracker(tmp_path / "spend.json", 10)
    a.add(0.30)
    b.add(0.01)  # b was created before a's update; must not reset the total to 0.01
    a.add(0.10)
    assert a.spent == b.spent == pytest.approx(0.41)


def test_rate_limiter_waits_for_the_window():
    from bench.llm import TokenRateLimiter

    now = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    lim = TokenRateLimiter(100, clock=lambda: now[0], sleep=sleep)
    assert lim.acquire(60) == 0
    assert lim.acquire(30) == 0  # 90 <= 100
    assert lim.acquire(30) > 59  # would exceed: waits until the first call leaves the window
