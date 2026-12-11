"""Convert the TACO PDF (Table 1) into data/reference/taco/taco.csv + one Markdown file per group."""

from __future__ import annotations

import csv
import re
import subprocess
import unicodedata
from pathlib import Path

VALUE = r"(?:\d+(?:,\d+)?[a-z]?|NA|Tr|\*)"
# Descriptions start with a capitalised word (never "Tr"/"NA"); trailing cells may be blank.
MAIN_ROW = re.compile(
    rf"^\s*(\d{{1,3}})\s+((?!Tr\s)[A-ZÀ-Ú][a-zà-ú].*?\S)\s{{2,}}((?:{VALUE}\s+){{7,10}}{VALUE})\s*$"
)
MINERAL_ROW = re.compile(rf"^\s*(\d{{1,3}})\s+((?:{VALUE}\s+){{3,}}{VALUE}.*)$")

GROUPS = [
    "Cereais e derivados",
    "Verduras, hortaliças e derivados",
    "Frutas e derivados",
    "Gorduras e óleos",
    "Pescados e frutos do mar",
    "Carnes e derivados",
    "Leite e derivados",
    "Bebidas (alcoólicas e não alcoólicas)",
    "Ovos e derivados",
    "Produtos açucarados",
    "Miscelâneas",
    "Outros alimentos industrializados",
    "Alimentos preparados",
    "Leguminosas e derivados",
    "Nozes e sementes",
]
# Main-page column order (after the description).
MAIN_COLS = [
    "umidade_pct",
    "kcal",
    "kj",
    "proteina_g",
    "lipidios_g",
    "colesterol_mg",
    "carboidrato_g",
    "fibra_g",
    "cinzas_g",
    "calcio_mg",
    "magnesio_mg",
]
# First minerals-page columns (later ones have blank cells, so we stop at sodium).
MINERAL_COLS = ["manganes_mg", "fosforo_mg", "ferro_mg", "sodio_mg"]
CSV_COLS = [
    "id",
    "grupo",
    "descricao",
    "kcal",
    "proteina_g",
    "lipidios_g",
    "carboidrato_g",
    "fibra_g",
    "calcio_mg",
    "ferro_mg",
    "sodio_mg",
]
EXPECTED_FOODS = 597
# Rows whose blank cells fall mid-row, so positional parsing can't place them. Values copied
# by hand from the PDF (page 50).
MANUAL_ROWS = {
    472: {
        "grupo": "Bebidas (alcoólicas e não alcoólicas)",
        "descricao": "Cana, aguardente 1",
        "kcal": 216.0,
        "kj": 902.0,
        "proteina_g": None,
        "lipidios_g": None,
        "carboidrato_g": None,
        "fibra_g": None,
        "calcio_mg": None,
        "ferro_mg": 0.0,
        "sodio_mg": 3.0,
    },
}


def parse_value(tok: str) -> float | None:
    if tok in ("NA", "*"):
        return None
    if tok == "Tr":
        return 0.0
    return float(re.sub(r"[a-z]$", "", tok).replace(",", "."))


def slug(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def table1_lines(text: str) -> list[str]:
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("Tabela 1. Composição"))
    end = next(i for i, ln in enumerate(lines) if ln.startswith("Tabela 2. Composição"))
    return lines[start:end]


def parse_table1(text: str) -> list[dict]:
    foods: dict[int, dict] = {}
    minerals: dict[int, list[str]] = {}
    group = None
    for line in table1_lines(text):
        stripped = line.strip()
        if stripped in GROUPS:
            group = stripped
            continue
        if m := MAIN_ROW.match(line):
            fid = int(m.group(1))
            toks = m.group(3).split()
            toks += ["NA"] * (len(MAIN_COLS) - len(toks))  # blank trailing cells
            vals = dict(zip(MAIN_COLS, map(parse_value, toks), strict=True))
            foods[fid] = {"id": fid, "grupo": group, "descricao": m.group(2), **vals}
        elif m := MINERAL_ROW.match(line):
            minerals.setdefault(int(m.group(1)), m.group(2).split())
    for fid, row in MANUAL_ROWS.items():
        foods.setdefault(fid, {"id": fid, **row})
    for fid, food in foods.items():
        if fid in MANUAL_ROWS:
            continue
        toks = minerals.get(fid, [])
        for col, tok in zip(MINERAL_COLS, toks, strict=False):
            food[col] = parse_value(tok)
    return [foods[k] for k in sorted(foods)]


def write_outputs(foods: list[dict], out_dir: Path, source_pdf: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "taco.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(foods)
    by_group: dict[str, list[dict]] = {}
    for food in foods:
        by_group.setdefault(food["grupo"], []).append(food)

    def fmt(v):
        return "NA" if v is None else f"{v:g}"

    for group, items in by_group.items():
        lines = [
            "---",
            "source: TACO - Tabela Brasileira de Composição de Alimentos, 4ª ed. (NEPA/Unicamp)",
            f'title: "TACO - {group}"',
            f"file: {source_pdf}",
            "---",
            f"# TACO - {group}",
            "",
            "Composição por 100 g de parte comestível. Tr = traço (0); NA = não analisado.",
            "",
            "| id | alimento | kcal | proteína (g) | lipídios (g) | carboidrato (g) | fibra (g) "
            "| cálcio (mg) | ferro (mg) | sódio (mg) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for x in items:
            lines.append(
                f"| {x['id']} | {x['descricao']} | {fmt(x['kcal'])} | {fmt(x['proteina_g'])} "
                f"| {fmt(x['lipidios_g'])} | {fmt(x['carboidrato_g'])} | {fmt(x['fibra_g'])} "
                f"| {fmt(x.get('calcio_mg'))} | {fmt(x.get('ferro_mg'))} "
                f"| {fmt(x.get('sodio_mg'))} |"
            )
        (out_dir / f"{slug(group)}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def pdf_text(pdf: Path) -> str:
    return subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True
    ).stdout


def build(pdf: Path, out_dir: Path) -> list[dict]:
    foods = parse_table1(pdf_text(pdf))
    if len(foods) != EXPECTED_FOODS:
        raise ValueError(f"parsed {len(foods)} foods, expected {EXPECTED_FOODS}")
    missing = [f["id"] for f in foods if f["grupo"] is None]
    if missing:
        raise ValueError(f"foods without group: {missing[:10]}")
    write_outputs(foods, out_dir, pdf.name)
    return foods
