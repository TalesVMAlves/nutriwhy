"""Compile each persona's records into an LLM Wiki, one week at a time."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import yaml

from bench.config import ROOT, load_run_config
from bench.datagen.ledger import END, START
from bench.harness import add_usage
from bench.llm import LLM, LLMError, Usage, cost_usd
from bench.tools import Corpus
from bench.wiki.lint import lint_message

SCHEMA = (Path(__file__).parent / "schema" / "AGENTS.md").read_text(encoding="utf-8")
WIKIS = ROOT / "wikis"
INGEST_LOGS = ROOT / "results" / "ingest"
REQUIRED = ("type", "title", "description", "tags", "timestamp", "valid_from", "sources")
SYSTEM_PAGES = ("index.md", "log.md")


def weeks() -> list[tuple[str, str]]:
    """(monday, sunday) for each week of the window."""
    out, d = [], START
    while d <= END:
        out.append((str(d), str(d + timedelta(6))))
        d += timedelta(7)
    return out


def git(wdir: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=bench", "-c", "user.email=bench@localhost", *args],
        cwd=wdir,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def frontmatter(text: str) -> dict:
    m = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    if not m:
        return {}
    try:
        return yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        return {}


def pages(wdir: Path) -> dict[str, str]:
    return {
        f.relative_to(wdir).as_posix(): f.read_text(encoding="utf-8")
        for f in sorted(wdir.rglob("*.md"))
        if ".git" not in f.parts and f.name not in SYSTEM_PAGES
    }


def write_index(wdir: Path) -> None:
    rows = []
    for path, text in pages(wdir).items():
        fm = frontmatter(text)
        rows.append(
            (
                fm.get("type", "?"),
                path,
                fm.get("title", path),
                fm.get("description", ""),
                fm.get("valid_from", ""),
            )
        )
    lines = ["# Índice da wiki", "", "Leia esta lista primeiro e abra as páginas relevantes.", ""]
    for t in sorted({r[0] for r in rows}):
        lines.append(f"## {t}")
        lines += [
            f"- [{title}]({p}) — {desc} (válido desde {vf})"
            for typ, p, title, desc, vf in sorted(rows)
            if typ == t
        ]
        lines.append("")
    (wdir / "index.md").write_text("\n".join(lines), encoding="utf-8")


def append_log(wdir: Path, entries: list[str]) -> None:
    with (wdir / "log.md").open("a", encoding="utf-8") as f:
        f.write("".join(e + "\n" for e in entries))


def safe_path(path: str) -> bool:
    return (
        path.endswith(".md")
        and not path.startswith("/")
        and ".." not in path.split("/")
        and path not in SYSTEM_PAGES
    )


def apply_files(wdir: Path, payload: dict) -> tuple[list[str], list[str]]:
    written, warnings = [], []
    for f in payload.get("files", []):
        path, content = f.get("path", ""), f.get("content", "")
        if not safe_path(path):
            warnings.append(f"rejected path {path!r}")
            continue
        missing = [k for k in REQUIRED if k not in frontmatter(content)]
        if missing:
            warnings.append(f"{path}: frontmatter missing {missing}")
        out = wdir / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content if content.endswith("\n") else content + "\n", encoding="utf-8")
        written.append(path)
    return written, warnings


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON object in response")
    obj = json.loads(m.group(0))
    if not isinstance(obj.get("files"), list):
        raise ValueError("JSON has no 'files' list")
    return obj


def ingest_message(today: str, current: dict[str, str], corpus: Corpus, paths: list[str]) -> str:
    cur = (
        "\n\n".join(
            f"=== {p} ===\n{t.strip()}" for p, t in current.items() if not p.startswith("weeks/")
        )
        or "(wiki vazia)"
    )
    new = "\n\n".join(f"=== {p} ===\n{corpus.read(p).strip()}" for p in paths)
    return (
        f"Data do ingest: {today}\n\n# Páginas atuais da wiki (exceto resumos semanais)\n"
        f"{cur}\n\n# Registros novos para integrar\n{new}"
    )


class CompilerError(ValueError):
    def __init__(self, msg: str, usage: Usage):
        super().__init__(msg)
        self.usage = usage


def call_compiler(llm: LLM, user: str, max_tokens: int, meta: dict):
    """Returns (payload, model, usage summed over attempts). Retries once on invalid or truncated JSON; failed attempts are still counted in the usage (wiki build cost)."""
    msgs = [{"role": "system", "content": SCHEMA}, {"role": "user", "content": user}]
    extra = {} if llm.mock else {"response_format": {"type": "json_object"}}
    total, last_err, model = Usage(), None, llm.model
    for attempt in range(2):
        r = llm.complete(
            msgs, max_tokens=max_tokens, metadata={**meta, "attempt": attempt}, extra=extra
        )
        add_usage(total, r.usage)
        model = r.model
        try:
            if r.finish_reason == "length":
                raise ValueError(f"output truncated at {max_tokens} tokens")
            return parse_json(r.text), model, total
        except (ValueError, json.JSONDecodeError) as e:
            last_err = e
            msgs = [
                *msgs,
                {"role": "assistant", "content": r.text[:2000]},
                {
                    "role": "user",
                    "content": (
                        f"Resposta inválida ({e}). Devolva só o JSON, incluindo apenas as páginas que "
                        "realmente mudaram, de forma concisa."
                    ),
                },
            ]
    raise CompilerError(f"compiler returned invalid JSON twice: {last_err}", total)


def log_usage(pid: str, row: dict) -> None:
    INGEST_LOGS.mkdir(parents=True, exist_ok=True)
    with (INGEST_LOGS / f"wiki_{pid}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_wiki(pid: str, llm: LLM, run_cfg: dict, lint: bool = True, wikis: Path = WIKIS) -> Path:
    wcfg = run_cfg["wiki"]
    wdir = wikis / pid
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True)
    git(wdir, "init", "-q")
    (wdir / "log.md").write_text("# Log da wiki\n\n", encoding="utf-8")
    for n, (monday, sunday) in enumerate(weeks(), 1):
        corpus = Corpus(pid, sunday)
        new = ["profile.md"] if n == 1 else []
        new += [p for p in corpus.records() if p[8:18] >= monday]
        stage_rows = [("ingest", ingest_message(sunday, pages(wdir), corpus, new))]
        if lint and n in wcfg.get("lint_after_weeks", []):
            stage_rows.append(("lint", None))
        for stage, user in stage_rows:
            if stage == "lint":
                user = lint_message(sunday, pages(wdir))
            meta = {"stage": f"wiki_{stage}", "pid": pid, "week": monday}
            row = {"pid": pid, "week": monday, "stage": stage, "sources": new}
            try:
                cap = wcfg["lint_max_tokens" if stage == "lint" else "ingest_max_tokens"]
                payload, model, usage = call_compiler(llm, user, cap, meta)
                written, warnings = apply_files(wdir, payload)
                row.update(
                    usage=asdict(usage),
                    cost_usd=cost_usd(llm.entry, usage),
                    model=model,
                    files_written=written,
                    warnings=warnings,
                    summary=payload.get("summary", ""),
                    error=None,
                )
            except (LLMError, ValueError) as e:
                row.update(error=f"{type(e).__name__}: {e}")
                if isinstance(e, CompilerError):
                    row.update(usage=asdict(e.usage), cost_usd=cost_usd(llm.entry, e.usage))
            log_usage(pid, row)
            entries = (
                [f"## [{sunday}] ingest | {p}" for p in new]
                if stage == "ingest"
                else [f"## [{sunday}] lint | {row.get('summary', '')}"]
            )
            append_log(wdir, entries)
        write_index(wdir)
        git(wdir, "add", "-A")
        git(wdir, "commit", "-q", "--allow-empty", "-m", f"week {monday}")
        git(wdir, "tag", f"snap-{sunday}")
    return wdir


SNAP_CACHE = ROOT / "results" / "wiki_snapshots"


_SNAP_LOCK = threading.Lock()


def snapshot_dir(pid: str, asked_at: str, wikis: Path = WIKIS, cache: Path = SNAP_CACHE) -> Path:
    """Materialize the snapshot tagged at asked_at (a Sunday) as a plain directory."""
    out = cache / pid / asked_at
    with _SNAP_LOCK:
        if not out.exists():
            tags = [t for t in git(wikis / pid, "tag").split() if t[5:] <= asked_at]
            if not tags:
                raise FileNotFoundError(f"no wiki snapshot for {pid} at {asked_at}")
            tmp = out.with_name(out.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            archive = subprocess.run(
                ["git", "archive", max(tags)], cwd=wikis / pid, capture_output=True, check=True
            ).stdout
            subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive, check=True)
            tmp.rename(out)
    return out


def mock_compiler(messages, tools) -> str:
    """Deterministic stand-in for the compiler: copies record bodies into weekly pages."""
    user = messages[-1]["content"]
    if user.startswith("Data da revisão"):
        return json.dumps({"files": [], "summary": "mock lint: sem mudanças"})
    today = re.search(r"Data do ingest: (\S+)", user).group(1)
    blocks = re.findall(
        r"=== (records/\S+|profile\.md) ===\n(.*?)(?=\n\n=== |\Z)",
        user.split("# Registros novos para integrar", 1)[1],
        re.DOTALL,
    )
    files, week_lines, srcs = [], [], []
    for path, body in blocks:
        body = re.sub(r"^---\n.*?\n---\n", "", body, flags=re.DOTALL).strip()
        if path == "profile.md":
            files.append(
                {
                    "path": "profile.md",
                    "content": page(
                        "Profile",
                        "Perfil",
                        "Dados estáveis da pessoa.",
                        today,
                        ["profile.md"],
                        body,
                    ),
                }
            )
            continue
        srcs.append(path)
        week_lines.append(f"### {path}\n{body}")
    if srcs:
        monday = srcs[0][8:18]
        files.append(
            {
                "path": f"weeks/{monday}.md",
                "content": page(
                    "WeeklySummary",
                    f"Semana de {monday}",
                    "Registros da semana.",
                    today,
                    srcs,
                    "\n\n".join(week_lines),
                ),
            }
        )
    return json.dumps(
        {"files": files, "summary": f"mock ingest de {len(blocks)} registros"}, ensure_ascii=False
    )


def page(typ, title, desc, today, sources, body) -> str:
    fm = {
        "type": typ,
        "title": title,
        "description": desc,
        "tags": [typ.lower()],
        "timestamp": today,
        "valid_from": today,
        "sources": sources,
    }
    return f"---\n{yaml.safe_dump(fm, allow_unicode=True, sort_keys=False)}---\n{body}\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--no-lint", action="store_true")
    ap.add_argument("--pids", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_run_config()
    pids = args.pids or [f"p{i:02d}" for i in range(1, cfg["scale"]["personas"] + 1)]
    llm = LLM("gen_prop", mock=args.mock, mock_responder=mock_compiler, run_cfg=cfg)
    shutil.rmtree(SNAP_CACHE, ignore_errors=True)
    for pid in pids:
        (INGEST_LOGS / f"wiki_{pid}.jsonl").unlink(missing_ok=True)
    with ThreadPoolExecutor(min(len(pids), cfg["concurrency"]["api"])) as pool:
        for wdir in pool.map(lambda p: build_wiki(p, llm, cfg, lint=not args.no_lint), pids):
            print(wdir, len(pages(wdir)), "pages")


if __name__ == "__main__":
    main()
