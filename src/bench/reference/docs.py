"""Convert single-document PDFs (articles, guidelines) to Markdown with source frontmatter."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

# (pdf name, output path relative to data/reference, title, source, url)
DOCS = [
    (
        "Terapia nutricional no diabetes tipo 1.pdf",
        "conditions/diabetes_tipo_1.md",
        "Terapia nutricional no diabetes tipo 1",
        "Diretriz da Sociedade Brasileira de Diabetes (SBD), 2024-2026",
        "https://diretriz.diabetes.org.br/terapia-nutricional-no-diabetes-tipo-1/",
    ),
    (
        "Assessment of Physical Activity and Energy Expenditure.pdf",
        "formulas/physical_activity_assessment.md",
        "Assessment of physical activity and energy expenditure: an overview of objective measures",
        "Hills, Mokhtar & Byrne (2014), Frontiers in Nutrition 1:5",
        "https://doi.org/10.3389/fnut.2014.00005",
    ),
]

BOILERPLATE = re.compile(
    r"^(\d+ of \d+|https?://\S+|Frontiers in Nutrition.*|www\.frontiersin\.org.*|\d{1,3})$"
)


def clean(text: str) -> str:
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.replace("\f", "\n").splitlines()]
    lines = [ln for ln in lines if not BOILERPLATE.match(ln)]
    text = "\n".join(lines)
    text = re.sub(r"-\n(?=[a-zà-ú])", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build(pdf_dir: Path, out_root: Path) -> list[Path]:
    written = []
    for pdf_name, rel, title, source, url in DOCS:
        text = subprocess.run(
            ["pdftotext", str(pdf_dir / pdf_name), "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        out = out_root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        front = f'---\nsource: {source}\ntitle: "{title}"\nurl: {url}\n---\n'
        out.write_text(f"{front}# {title}\n\n{clean(text)}\n", encoding="utf-8")
        written.append(out)
    return written
