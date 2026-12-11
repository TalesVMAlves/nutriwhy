"""Figures: grouped bars (score x category x method) and quality-vs-cost scatter."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bench.config import ROOT  # noqa: E402

STATS, FIGS = ROOT / "results" / "stats", ROOT / "results" / "figures"
ORDER = ["closed_book", "rag_dense", "rag_hybrid", "cag", "grep", "wiki", "oracle"]
LABEL = {
    "closed_book": "Closed-book",
    "rag_dense": "RAG denso",
    "rag_hybrid": "RAG híbrido",
    "cag": "CAG",
    "grep": "Grep",
    "wiki": "LLM Wiki",
    "oracle": "Oráculo",
}
GEN_LABEL = {"gen_prop": "gpt-6-luna", "gen_open": "Llama 3.2 3B"}
CAT_PT = {
    "single_fact_personal": "Fato pessoal",
    "single_fact_reference": "Fato referência",
    "multi_hop": "Multi-hop",
    "knowledge_update": "Atualização",
    "temporal": "Temporal",
    "aggregation": "Agregação",
    "recommendation": "Recomendação",
    "abstention": "Abstenção",
}


# Print-friendly (SBC asks for grayscale): gray shades plus hatches tell the methods apart.
STYLE = {
    "closed_book": ("#ffffff", ""),
    "rag_dense": ("#d9d9d9", ""),
    "rag_hybrid": ("#bdbdbd", "//"),
    "cag": ("#969696", ""),
    "grep": ("#737373", ".."),
    "wiki": ("#252525", ""),
    "oracle": ("#ffffff", "xx"),
}
# Label offsets (points) for the scatter, to keep close points readable.
OFFSETS = {"grep": (4, -10), "wiki": (4, 4), "rag_dense": (4, -10), "rag_hybrid": (4, 4)}


def grouped_bars(by_cat: pd.DataFrame, gen: str) -> None:
    d = by_cat[by_cat.generator == gen].pivot(index="category", columns="method", values="score")
    d = d.reindex(
        index=[c for c in CAT_PT if c in d.index], columns=[m for m in ORDER if m in d.columns]
    )
    x, w = np.arange(len(d.index)), 0.8 / max(len(d.columns), 1)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, m in enumerate(d.columns):
        color, hatch = STYLE[m]
        ax.bar(
            x + i * w - 0.4 + w / 2,
            d[m],
            w,
            label=LABEL[m],
            color=color,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.set_xticks(x, [CAT_PT[c] for c in d.index], rotation=20, ha="right")
    ax.set_ylabel("Escore médio (0-1)")
    ax.set_ylim(0, 1.02)
    ax.legend(ncol=7, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / f"bars_{gen}.pdf")
    plt.close(fig)


def scatter(summary: pd.DataFrame, gen: str = "gen_prop") -> None:
    """Quality vs cost for the API generator (local Llama has no per-token price)."""
    g = summary[summary.generator == gen]
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.scatter(g.cost_per_q * 100, g["mean"], color="black", s=18)
    for _, r in g.iterrows():
        ax.annotate(
            LABEL.get(r.method, r.method),
            (r.cost_per_q * 100, r["mean"]),
            fontsize=8,
            xytext=OFFSETS.get(r.method, (4, 4)),
            textcoords="offset points",
        )
    ax.set_xlabel(f"Custo por 100 perguntas (US$), {GEN_LABEL[gen]}")
    ax.set_ylabel("Escore médio (0-1)")
    ax.set_xlim(left=0, right=max(g.cost_per_q * 100) * 1.25)
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "quality_vs_cost.pdf")
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    by_cat = pd.read_csv(STATS / "by_category.csv")
    for gen in by_cat.generator.unique():
        grouped_bars(by_cat, gen)
    scatter(pd.read_csv(STATS / "summary.csv"))
    print(f"figures in {FIGS}")


if __name__ == "__main__":
    main()
