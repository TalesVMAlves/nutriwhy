"""File tools (grep / read_file / list_dir) over one persona's view of the corpus."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from bench.config import ROOT
from bench.llm import estimate_tokens

DATA = ROOT / "data"


def record_date(name: str) -> str:
    return name[:10]


class Corpus:
    def __init__(
        self,
        pid: str,
        asked_at: str,
        wiki_dir: Path | None = None,
        include_records: bool = True,
        data_dir: Path = DATA,
    ):
        self.pid, self.asked_at = pid, asked_at
        files: dict[str, Path] = {}
        pdir = data_dir / "personas" / pid
        files["profile.md"] = pdir / "profile.md"
        if include_records:
            for f in sorted((pdir / "records").glob("*.md")):
                if record_date(f.name) <= asked_at:
                    files[f"records/{f.name}"] = f
        ref = data_dir / "reference"
        for f in sorted(ref.rglob("*.md")):
            if "_pdf" not in f.parts:
                files[f"reference/{f.relative_to(ref).as_posix()}"] = f
        if wiki_dir is not None:
            for f in sorted(wiki_dir.rglob("*.md")):
                if ".git" not in f.parts:
                    files[f"wiki/{f.relative_to(wiki_dir).as_posix()}"] = f
        self.files = files

    def paths(self, prefix: str = "") -> list[str]:
        prefix = prefix.strip("/")
        return [p for p in self.files if not prefix or p == prefix or p.startswith(prefix + "/")]

    def read(self, path: str) -> str:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path].read_text(encoding="utf-8")

    def records(self) -> list[str]:
        return [p for p in self.files if p.startswith("records/")]

    def reference(self) -> list[str]:
        return [p for p in self.files if p.startswith("reference/")]


TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "Lista arquivos e pastas em um caminho (vazio = raiz).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Busca uma expressão regular (sem diferenciar maiúsculas) nos arquivos "
            "sob um caminho. Retorna até 30 linhas 'arquivo:linha: texto'.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Lê um arquivo a partir da linha `offset` (0-based), até `limit` linhas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
]


def _str_arg(args: dict, key: str, default: str | None = None) -> str:
    """Tool arguments come from the model: require a string (no silent coercion)."""
    if key not in args:
        if default is None:
            raise KeyError(f"falta o argumento '{key}'")
        return default
    val = args[key]
    if not isinstance(val, str):
        raise TypeError(f"'{key}' deve ser texto, recebido {type(val).__name__}")
    return val


@dataclass
class ToolBox:
    """Executes tool calls with shared caps (same for Grep and Wiki agents)."""

    corpus: Corpus
    max_calls: int
    max_tokens_read: int
    calls: int = 0
    tokens_read: int = 0
    files_seen: list[str] = field(default_factory=list)

    @property
    def exhausted(self) -> bool:
        return self.calls >= self.max_calls or self.tokens_read >= self.max_tokens_read

    def _charge(self, text: str) -> str:
        budget = self.max_tokens_read - self.tokens_read
        if budget <= 0:
            return "[limite de leitura atingido]"
        cost = estimate_tokens(text)
        if cost > budget:
            text = text[: budget * 4] + "\n[limite de leitura atingido: saída cortada]"
            cost = budget
        self.tokens_read += cost
        return text

    def _seen(self, path: str):
        if path not in self.files_seen:
            self.files_seen.append(path)

    def run(self, name: str, args: dict) -> str:
        self.calls += 1
        if self.calls > self.max_calls:
            return "[limite de chamadas de ferramenta atingido]"
        try:
            if name == "list_dir":
                out = self.list_dir(_str_arg(args, "path", ""))
            elif name == "grep":
                out = self.grep(_str_arg(args, "pattern"), _str_arg(args, "path", ""))
            elif name == "read_file":
                out = self.read_file(
                    _str_arg(args, "path"),
                    int(args.get("offset", 0) or 0),
                    int(args.get("limit", 200) or 200),
                )
            else:
                out = f"[ferramenta desconhecida: {name}]"
        except FileNotFoundError as e:
            out = f"[arquivo não encontrado: {e}]"
        except Exception as e:  # noqa: BLE001 - a bad tool call must never crash the run
            out = f"[argumentos inválidos: {type(e).__name__}: {e}]"
        return self._charge(out)

    def list_dir(self, path: str = "") -> str:
        prefix = path.strip("/")
        entries = set()
        for p in self.corpus.paths(prefix):
            rest = p[len(prefix) :].lstrip("/") if prefix else p
            head = rest.split("/", 1)
            entries.add(head[0] + ("/" if len(head) > 1 else ""))
        return "\n".join(sorted(entries)) or "[vazio ou inexistente]"

    def grep(self, pattern: str, path: str = "") -> str:
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return f"[regex inválida: {e}]"
        hits = []
        for p in self.corpus.paths(path):
            for i, line in enumerate(self.corpus.read(p).splitlines()):
                if rx.search(line):
                    hits.append(f"{p}:{i}: {line.strip()[:200]}")
                    if len(hits) >= 30:
                        return "\n".join(hits) + "\n[mais resultados omitidos]"
        return "\n".join(hits) or "[nenhum resultado]"

    def read_file(self, path: str, offset: int = 0, limit: int = 200) -> str:
        lines = self.corpus.read(path).splitlines()
        self._seen(path)
        chunk = lines[max(0, int(offset)) : max(0, int(offset)) + max(1, int(limit))]
        more = "" if offset + limit >= len(lines) else f"\n[... {len(lines)} linhas no total]"
        return "\n".join(chunk) + more
