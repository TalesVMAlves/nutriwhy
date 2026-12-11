"""Build the whole reference corpus: `uv run python -m bench.reference.build`."""

from __future__ import annotations

from bench.config import ROOT
from bench.nutrition import HOUSEHOLD_MD, write_household_measures
from bench.reference import docs, guia, taco

REF = ROOT / "data" / "reference"
PDF = REF / "_pdf"


def main() -> None:
    foods = taco.build(PDF / "taco_4_edicao_ampliada_e_revisada.pdf", REF / "taco")
    chapters = guia.build(PDF / "guia_alimentar_populacao_brasileira.pdf", REF / "guia")
    others = docs.build(PDF, REF)
    write_household_measures(ROOT / "data" / HOUSEHOLD_MD)
    print(f"TACO: {len(foods)} foods; Guia: {len(chapters)} chapters; other docs: {len(others)}")
    print("formulas/energy.md is hand-written and versioned; not regenerated.")


if __name__ == "__main__":
    main()
