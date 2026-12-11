"""Word cloud of a representative sample of the benchmark questions (horizontal text only)."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from wordcloud import WordCloud  # noqa: E402

from bench.config import ROOT, load_run_config  # noqa: E402

FIGS = ROOT / "results" / "figures"
STOPWORDS_PT = set(
    [
        "a",
        "à",
        "ao",
        "aos",
        "as",
        "às",
        "até",
        "com",
        "como",
        "da",
        "das",
        "de",
        "do",
        "dos",
        "e",
        "é",
        "em",
        "entre",
        "era",
        "eu",
        "foi",
        "foram",
        "há",
        "isso",
        "já",
        "mais",
        "me",
        "meu",
        "minha",
        "meus",
        "minhas",
        "na",
        "nas",
        "no",
        "nos",
        "o",
        "os",
        "ou",
        "para",
        "pela",
        "pelo",
        "por",
        "qual",
        "quais",
        "quando",
        "quanto",
        "quantos",
        "quantas",
        "que",
        "se",
        "sem",
        "ser",
        "seu",
        "sua",
        "são",
        "tem",
        "ter",
        "tinha",
        "um",
        "uma",
        "umas",
        "uns",
        "vez",
        "você",
        "segundo",
        "hoje",
        "dia",
        "dias",
        "semana",
        "última",
        "último",
        "sobre",
        "tenho",
        "posso",
        "poderia",
        "sugere",
    ]
)


def template(question: str) -> str:
    q = re.sub(r"\d{2}/\d{2}/\d{4}", "<data>", question)
    q = re.sub(r"\d+([.,]\d+)?", "<n>", q)
    q = re.sub(r"(<n> g de|comer|gosto de|o/a|alergia a) [^?]+", r"\1 <item>", q)
    return q


def sample(questions: list[dict], per_category: int, seed: int) -> list[dict]:
    rng = random.Random(f"wordcloud-{seed}")
    by_cat: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for q in questions:
        by_cat[q["category"]][template(q["question"])].append(q)
    picked = []
    for cat in sorted(by_cat):
        templates = sorted(by_cat[cat])
        for t in rng.sample(templates, min(per_category, len(templates))):
            picked.append(rng.choice(by_cat[cat][t]))
    return picked


def save(wc: WordCloud, stem: str, figsize: tuple[float, float]) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=figsize)
    plt.imshow(wc.recolor(color_func=lambda *a, **k: "rgb(40,40,40)"), interpolation="bilinear")
    plt.axis("off")
    fig.tight_layout(pad=0)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def word_cloud(picked: list[dict], seed: int) -> WordCloud:
    text = " ".join(q["question"] for q in picked)
    text = re.sub(r"\d{2}/\d{2}/\d{4}|\d+([.,]\d+)?", " ", text)
    return WordCloud(
        width=1600,
        height=800,
        background_color="white",
        prefer_horizontal=1.0,
        stopwords=STOPWORDS_PT,
        collocations=False,
        min_font_size=10,
        max_font_size=150,
        relative_scaling=0.35,  # frequency matters, but no single word dominates
        regexp=r"[a-záàâãéêíóôõúç]{3,}",  # words only: no digits, units or punctuation
        random_state=seed,
    ).generate(text.lower())


def phrase_cloud(picked: list[dict], questions: list[dict], seed: int) -> WordCloud:
    """Whole questions as items, sized by how many test questions share their template."""
    counts = Counter(template(q["question"]) for q in questions)
    freqs = {q["question"]: counts[template(q["question"])] for q in picked}
    for max_font in range(60, 14, -2):  # shrink until every phrase fits (none dropped)
        wc = WordCloud(
            width=2400,
            height=1150,
            background_color="white",
            prefer_horizontal=1.0,
            min_font_size=24,  # long, rare questions must stay readable in print
            max_font_size=max_font,
            relative_scaling=0.25,  # size follows template frequency, compressed
            margin=6,
            random_state=seed,
        ).generate_from_frequencies(freqs)
        if len(wc.layout_) == len(freqs):
            return wc
    raise RuntimeError("phrases do not fit; use fewer questions or a larger canvas")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-category", type=int, default=3)
    ap.add_argument("--mode", choices=["words", "phrases", "both"], default="both")
    args = ap.parse_args(argv)
    cfg = load_run_config()
    path = ROOT / "data" / "questions" / f"{args.split}.jsonl"
    questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    picked = sample(questions, args.per_category, cfg["seed"])
    if args.mode in ("words", "both"):
        save(word_cloud(picked, cfg["seed"]), "wordcloud_questions", (8, 4))
        print(f"words   -> {FIGS / 'wordcloud_questions.pdf'}")
    if args.mode in ("phrases", "both"):
        save(phrase_cloud(picked, questions, cfg["seed"]), "wordcloud_questions_phrases", (8, 3.9))
        print(f"phrases -> {FIGS / 'wordcloud_questions_phrases.pdf'}")
    (FIGS / "wordcloud_questions_sample.json").write_text(
        json.dumps(
            [{k: q[k] for k in ("qid", "category", "question")} for q in picked],
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"{len(picked)} questions ({args.per_category} templates per category)")


if __name__ == "__main__":
    main()
