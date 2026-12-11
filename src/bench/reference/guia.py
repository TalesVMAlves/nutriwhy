"""Split the Guia Alimentar PDF into one Markdown file per chapter (data/reference/guia/)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

SOURCE = "Guia Alimentar para a População Brasileira, 2ª ed. (Ministério da Saúde, 2014)"
URL = "https://bvsms.saude.gov.br/bvs/publicacoes/guia_alimentar_populacao_brasileira_2ed.pdf"

# (marker regex at line start, output slug, title)
CHAPTERS = [
    (r"INTRODUÇÃO$", "00_introducao", "Introdução"),
    (r"CAPÍTULO 1\.$", "01_principios", "Capítulo 1 - Princípios"),
    (r"CAPÍTULO 2\.$", "02_a_escolha_dos_alimentos", "Capítulo 2 - A escolha dos alimentos"),
    (r"CAPÍTULO 3\.$", "03_dos_alimentos_a_refeicao", "Capítulo 3 - Dos alimentos à refeição"),
    (r"CAPÍTULO 4\.$", "04_o_ato_de_comer", "Capítulo 4 - O ato de comer e a comensalidade"),
    (r"CAPÍTULO 5\.$", "05_obstaculos", "Capítulo 5 - A compreensão e a superação de obstáculos"),
    (r"DEZ PASSOS PARA$", "06_dez_passos", "Dez passos para uma alimentação adequada e saudável"),
]
END_MARKER = r"PARA SABER MAIS$"  # bibliography and annexes are not included

LIGATURES = {"´": "fi", "µ": "fl", "Ç": "Ú"}
GARBLED = re.compile(r"[\x00-\x08\x0b-\x1f´µ]|[a-z~}\]][A-Z]|[A-Z]{2}[a-z~}\]]")


def _decode_char(c: str) -> str:
    if c in LIGATURES:
        return LIGATURES[c]
    code = ord(c) + 29
    if code >= 0x80:
        return bytes([code + 1]).decode("mac_roman")
    return chr(code)


def fix_garbled(text: str) -> str:
    def fix_token(tok: str) -> str:
        return "".join(map(_decode_char, tok)) if GARBLED.search(tok) else tok

    return "\n".join(" ".join(fix_token(t) for t in line.split(" ")) for line in text.splitlines())


def clean(text: str) -> str:
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in fix_garbled(text).splitlines()]
    lines = [ln for ln in lines if not re.fullmatch(r"\d{1,3}", ln)]  # page numbers
    text = "\n".join(lines)
    text = re.sub(r"-\n(?=[a-zà-ú])", "", text)  # re-join hyphenated words
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_chapters(text: str) -> dict[str, tuple[str, str]]:
    lines = text.splitlines()

    def find(pattern: str, start: int = 0) -> int:
        rx = re.compile(r"^\s*" + pattern)
        return next(i for i in range(start, len(lines)) if rx.match(lines[i]))

    starts = [find(p) for p, _, _ in CHAPTERS]
    end = find(END_MARKER, starts[-1])
    out = {}
    for i, (_, slug, title) in enumerate(CHAPTERS):
        stop = starts[i + 1] if i + 1 < len(CHAPTERS) else end
        out[slug] = (title, clean("\n".join(lines[starts[i] : stop])))
    return out


def build(pdf: Path, out_dir: Path) -> dict[str, tuple[str, str]]:
    text = subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True
    ).stdout
    chapters = split_chapters(text)
    out_dir.mkdir(parents=True, exist_ok=True)
    for slug, (title, body) in chapters.items():
        front = f'---\nsource: {SOURCE}\ntitle: "{title}"\nurl: {URL}\n---\n'
        (out_dir / f"{slug}.md").write_text(f"{front}# {title}\n\n{body}\n", encoding="utf-8")
    return chapters
