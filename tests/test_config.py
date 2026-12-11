from bench.config import (
    MODEL_SECTIONS,
    config_hash,
    load_models_config,
    load_run_config,
    model_entry,
    stable_hash,
)


def test_run_config_has_shared_caps():
    cfg = load_run_config()
    assert cfg["decoding"]["temperature"] == 0
    assert cfg["agent"] == {"max_tool_calls": 10, "max_tokens_read": 8000}
    assert cfg["context_budget_tokens"] == 8000
    assert cfg["rag"]["chunk_tokens"] == 512 and cfg["rag"]["chunk_overlap"] == 64
    assert isinstance(cfg["seed"], int)


def test_models_config_sections_and_mock():
    cfg = load_models_config()
    for section in (*MODEL_SECTIONS, "embedding", "mock"):
        assert section in cfg
    assert len(cfg["generators"]) == 2
    assert 2 <= len(cfg["judges"]) <= 3
    assert model_entry(cfg, "mock")["model"].startswith("mock/")
    assert model_entry(cfg, "gen_open") is cfg["generators"]["gen_open"]


def test_hashes_are_stable_and_order_independent():
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
    run, models = load_run_config(), load_models_config()
    assert config_hash(run, models) == config_hash(run, models)
    changed = {**run, "seed": run["seed"] + 1}
    assert config_hash(changed, models) != config_hash(run, models)
