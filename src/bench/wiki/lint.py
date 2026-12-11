"""Wiki lint: the LLM review prompt (run from ingest.py) and a structural check in code."""

from __future__ import annotations

from pathlib import Path

REQUIRED_PAGES = (
    "profile.md",
    "goals.md",
    "restrictions.md",
    "preferences.md",
    "weight.md",
    "timeline.md",
)


def lint_message(today: str, current: dict[str, str]) -> str:
    allp = "\n\n".join(f"=== {p} ===\n{t.strip()}" for p, t in current.items())
    return (
        f"Data da revisão (lint): {today}\n\nRevise a wiki inteira: contradições, fatos "
        "desatualizados sem marcação de substituição, frontmatter incompleto, páginas "
        "obrigatórias ausentes. Corrija apenas o necessário: devolva SOMENTE as páginas que "
        "precisam de correção (nunca reescreva páginas corretas nem resumos semanais sem erro). "
        "Se nada precisar de correção, devolva files vazio.\n\n" + allp
    )


def structural_issues(wdir: Path) -> list[str]:
    """Code-side lint (no LLM): missing required pages, broken frontmatter, orphan pages."""
    from bench.wiki.ingest import REQUIRED, frontmatter, pages

    issues, all_pages = [], pages(wdir)
    issues += [f"missing page {p}" for p in REQUIRED_PAGES if p not in all_pages]
    for path, text in all_pages.items():
        missing = [k for k in REQUIRED if k not in frontmatter(text)]
        if missing:
            issues.append(f"{path}: frontmatter missing {missing}")
    index = (wdir / "index.md").read_text(encoding="utf-8") if (wdir / "index.md").exists() else ""
    issues += [f"orphan page {p}" for p in all_pages if f"({p})" not in index]
    return issues
