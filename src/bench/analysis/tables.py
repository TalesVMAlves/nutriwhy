"""LaTeX tables for the paper (Portuguese labels, decimal comma)."""

from __future__ import annotations

import pandas as pd

from bench.analysis.figures import CAT_PT, GEN_LABEL, LABEL, ORDER
from bench.config import ROOT

STATS, OUT = ROOT / "results" / "stats", ROOT / "paper" / "tables"
GENS = ("gen_prop", "gen_open")
CAT_SHORT = {
    "single_fact_personal": "Pessoal",
    "single_fact_reference": "Ref.",
    "multi_hop": "Multi-hop",
    "knowledge_update": "Atualiz.",
    "temporal": "Temporal",
    "aggregation": "Agreg.",
    "recommendation": "Recom.",
    "abstention": "Abst.",
}


def br(x: float, nd: int = 2) -> str:
    """Portuguese decimal comma."""
    return f"{x:.{nd}f}".replace(".", ",")


def main_table(summary: pd.DataFrame) -> str:
    gens = [g for g in GENS if g in set(summary.generator)]
    lines = [
        r"\begin{tabular}{l" + "rr" * len(gens) + "}",
        r"\hline",
        "Método & "
        + " & ".join(rf"\multicolumn{{2}}{{c}}{{{GEN_LABEL[g]}}}" for g in gens)
        + r" \\",
        " & " + " & ".join(["Escore [IC 95\\%]", "US\\$/100 perg."] * len(gens)) + r" \\",
        r"\hline",
    ]
    for m in ORDER:
        cells = []
        for g in gens:
            r = summary[(summary.method == m) & (summary.generator == g)]
            if r.empty:
                cells += ["--", "--"]
            else:
                r = r.iloc[0]
                cells += [
                    f"{br(r['mean'])} [{br(r.ci_low)}; {br(r.ci_high)}]",
                    br(100 * r.cost_per_q, 3),
                ]
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines)


def category_table(by_cat: pd.DataFrame, gen: str) -> str:
    d = by_cat[by_cat.generator == gen].pivot(index="method", columns="category", values="score")
    cats = [c for c in CAT_PT if c in d.columns]
    lines = [
        r"\begin{tabular}{l" + "r" * len(cats) + "}",
        r"\hline",
        "Método & " + " & ".join(CAT_SHORT[c] for c in cats) + r" \\",
        r"\hline",
    ]
    for m in [m for m in ORDER if m in d.index]:
        lines.append(f"{LABEL[m]} & " + " & ".join(br(d.loc[m, c]) for c in cats) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(STATS / "summary.csv")
    by_cat = pd.read_csv(STATS / "by_category.csv")
    (OUT / "resultados_gerais.tex").write_text(main_table(summary), encoding="utf-8")
    for gen in by_cat.generator.unique():
        (OUT / f"por_categoria_{gen}.tex").write_text(category_table(by_cat, gen), encoding="utf-8")
    print(f"tables in {OUT}")


if __name__ == "__main__":
    main()
