"""Config loading and provenance helpers (config hash, prompt hash, git commit)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from functools import cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"

MODEL_SECTIONS = ("generators", "judges", "datagen")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_run_config(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or CONFIG_DIR / "run.yaml")


def load_models_config(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or CONFIG_DIR / "models.yaml")


def model_entry(models_cfg: dict[str, Any], key: str) -> dict[str, Any]:
    """Look up a model by key (e.g. 'gen_open', 'judge_1', 'mock') across sections."""
    if key == "mock":
        return models_cfg["mock"]
    for section in MODEL_SECTIONS:
        entries = models_cfg.get(section) or {}
        if key in entries:
            return entries[key]
    raise KeyError(f"model key {key!r} not found in models.yaml sections {MODEL_SECTIONS}")


def stable_hash(obj: Any, length: int = 16) -> str:
    """SHA-256 of a canonical JSON dump; used for config and prompt hashes."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:length]


def config_hash(run_cfg: dict[str, Any], models_cfg: dict[str, Any]) -> str:
    return stable_hash({"run": run_cfg, "models": models_cfg})


@cache
def git_commit() -> str:
    """Current commit sha, suffixed with '-dirty' if the tree has changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha
