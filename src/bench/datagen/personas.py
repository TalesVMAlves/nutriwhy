"""Hand-designed persona seeds (fictional) with their planted events."""

from __future__ import annotations

from pathlib import Path

import yaml

CONSULT_DATES = ["2026-03-02", "2026-03-16", "2026-03-30", "2026-04-13"]

PERSONAS: list[dict] = [
    {
        "pid": "p01",
        "name": "Ana",
        "age": 34,
        "sex": "F",
        "height_cm": 165,
        "weight_kg_start": 78.0,
        "activity": "moderate",
        "goal_start": "lose",
        "kcal_target_start": 1800,
        "restrictions": ["lactose_intolerance"],
        "conditions": [],
        "preferences": {"likes": ["feijao", "frango"], "dislikes": ["quiabo"]},
        "adherence": 1.0,
        "routine": "Analista de RH, trabalha em escritório, almoça em restaurante por quilo "
        "perto do trabalho e janta em casa. Faz pilates três vezes por semana.",
        "events": [
            {
                "type": "corrected_entry",
                "date": "2026-03-11",
                "food": "arroz",
                "meal": "lunch",
                "wrong": 6,
                "right": 3,
            },
            {"type": "new_allergy", "date": "2026-03-19", "value": "amendoim"},
            {"type": "target_change", "date": "2026-03-30", "value": 1600},
            {"type": "plateau", "date": "2026-04-06", "until": "2026-04-26"},
        ],
    },
    {
        "pid": "p02",
        "name": "Bruno",
        "age": 45,
        "sex": "M",
        "height_cm": 178,
        "weight_kg_start": 96.0,
        "activity": "sedentary",
        "goal_start": "lose",
        "kcal_target_start": 2000,
        "restrictions": [],
        "conditions": [],
        "preferences": {"likes": ["patinho", "arroz"], "dislikes": ["salmao"]},
        "adherence": 1.05,
        "routine": "Motorista de aplicativo, come em horários irregulares e costuma pular o café "
        "da manhã. Quer perder peso por recomendação médica.",
        "events": [
            {"type": "new_condition", "date": "2026-03-16", "value": "hipertensao"},
            {"type": "travel_week", "date": "2026-03-23", "until": "2026-03-29"},
            {"type": "preference_flip", "date": "2026-04-08", "food": "salmao", "to": "likes"},
            {"type": "target_change", "date": "2026-04-13", "value": 1900},
        ],
    },
    {
        "pid": "p03",
        "name": "Carla",
        "age": 27,
        "sex": "F",
        "height_cm": 160,
        "weight_kg_start": 52.0,
        "activity": "active",
        "goal_start": "gain",
        "kcal_target_start": 2400,
        "restrictions": ["vegetarian"],
        "conditions": [],
        "preferences": {"likes": ["lentilha", "banana"], "dislikes": ["beterraba"]},
        "adherence": 0.97,
        "routine": "Estudante de educação física, vegetariana há 5 anos, treina musculação "
        "cinco vezes por semana e quer ganhar massa.",
        "events": [
            {
                "type": "corrected_entry",
                "date": "2026-03-05",
                "food": "lentilha",
                "meal": "dinner",
                "wrong": 1,
                "right": 2,
            },
            {"type": "travel_week", "date": "2026-04-06", "until": "2026-04-12"},
            {"type": "goal_change", "date": "2026-04-13", "value": "maintain", "kcal_target": 2200},
        ],
    },
    {
        "pid": "p04",
        "name": "Diego",
        "age": 31,
        "sex": "M",
        "height_cm": 182,
        "weight_kg_start": 80.0,
        "activity": "very_active",
        "goal_start": "maintain",
        "kcal_target_start": 3000,
        "restrictions": [],
        "conditions": ["diabetes_tipo_1"],
        "preferences": {"likes": ["frango", "batata"], "dislikes": ["refrigerante"]},
        "adherence": 1.0,
        "routine": "Ciclista amador com diabetes tipo 1 desde a adolescência; usa contagem de "
        "carboidratos e treina de manhã cedo.",
        "events": [
            {"type": "preference_flip", "date": "2026-03-12", "food": "cuscuz", "to": "likes"},
            {
                "type": "corrected_entry",
                "date": "2026-03-25",
                "food": "batata",
                "meal": "dinner",
                "wrong": 3,
                "right": 1,
            },
            {"type": "target_change", "date": "2026-03-30", "value": 3200},
        ],
    },
    {
        "pid": "p05",
        "name": "Elisa",
        "age": 58,
        "sex": "F",
        "height_cm": 158,
        "weight_kg_start": 70.0,
        "activity": "light",
        "goal_start": "lose",
        "kcal_target_start": 1500,
        "restrictions": ["celiac"],
        "conditions": [],
        "preferences": {"likes": ["mamao", "abobora"], "dislikes": ["sardinha"]},
        "adherence": 1.0,
        "routine": "Professora aposentada, doença celíaca diagnosticada há 10 anos; caminha "
        "todas as manhãs e cozinha em casa.",
        "events": [
            {"type": "plateau", "date": "2026-03-16", "until": "2026-04-05"},
            {"type": "new_allergy", "date": "2026-03-26", "value": "ovo"},
            {"type": "new_condition", "date": "2026-03-30", "value": "hipertensao"},
            {"type": "goal_change", "date": "2026-04-13", "value": "maintain", "kcal_target": 1700},
        ],
    },
    {
        "pid": "p06",
        "name": "Fábio",
        "age": 22,
        "sex": "M",
        "height_cm": 175,
        "weight_kg_start": 63.0,
        "activity": "moderate",
        "goal_start": "gain",
        "kcal_target_start": 2800,
        "restrictions": [],
        "conditions": [],
        "preferences": {"likes": ["atum", "pao_frances"], "dislikes": ["couve"]},
        "adherence": 0.95,
        "routine": "Estagiário de engenharia, mora sozinho, cozinha pouco e come muitos lanches "
        "rápidos; quer ganhar peso.",
        "events": [
            {"type": "new_allergy", "date": "2026-03-10", "value": "frutos_do_mar"},
            {"type": "target_change", "date": "2026-03-16", "value": 3000},
            {"type": "preference_flip", "date": "2026-04-02", "food": "couve", "to": "likes"},
            {"type": "travel_week", "date": "2026-04-20", "until": "2026-04-26"},
        ],
    },
]

GOAL_PT = {"lose": "perder peso", "maintain": "manter o peso", "gain": "ganhar peso"}
LABEL_PT = {
    "lactose_intolerance": "intolerância à lactose",
    "celiac": "doença celíaca (sem glúten)",
    "vegetarian": "vegetariana(o)",
    "amendoim": "alergia a amendoim",
    "frutos_do_mar": "alergia a frutos do mar",
    "ovo": "alergia a ovo",
    "hipertensao": "hipertensão",
    "diabetes_tipo_1": "diabetes tipo 1",
}


def get(pid: str) -> dict:
    return next(p for p in PERSONAS if p["pid"] == pid)


def write_profile(persona: dict, out_dir: Path) -> Path:
    """profile.md: the static baseline at the start of the window (what Closed-book sees)."""
    from bench.nutrition import resolve

    front = {
        k: persona[k]
        for k in (
            "pid",
            "name",
            "age",
            "sex",
            "height_cm",
            "weight_kg_start",
            "activity",
            "goal_start",
            "kcal_target_start",
            "restrictions",
            "conditions",
        )
    }
    front["preferences"] = {
        k: [resolve(f).name for f in v] for k, v in persona["preferences"].items()
    }
    restr = ", ".join(LABEL_PT[r] for r in persona["restrictions"] + persona["conditions"])
    body = (
        f"{persona['name']}, {persona['age']} anos. {persona['routine']}\n\n"
        f"Objetivo inicial: {GOAL_PT[persona['goal_start']]}, meta de "
        f"{persona['kcal_target_start']} kcal/dia."
        + (f" Restrições e condições: {restr}." if restr else "")
    )
    path = out_dir / "profile.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    dump = yaml.safe_dump(front, allow_unicode=True, sort_keys=False)
    path.write_text(f"---\n{dump}---\n{body}\n", encoding="utf-8")
    return path
