"""TACO lookup, energy formulas and the household-portion food catalog used by datagen."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from functools import cache

from bench.config import ROOT

TACO_CSV = ROOT / "data" / "reference" / "taco" / "taco.csv"

ACTIVITY_FACTORS = {
    "sedentary": 1.2,
    "light": 1.375,
    "moderate": 1.55,
    "active": 1.725,
    "very_active": 1.9,
}


def mifflin_bmr(sex: str, weight_kg: float, height_cm: float, age: int) -> float:
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    return base + 5 if sex == "M" else base - 161


def tdee(sex: str, weight_kg: float, height_cm: float, age: int, activity: str) -> float:
    return mifflin_bmr(sex, weight_kg, height_cm, age) * ACTIVITY_FACTORS[activity]


@cache
def taco() -> dict[int, dict]:
    with TACO_CSV.open(encoding="utf-8") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def taco_per100(taco_id: int, col: str, default: float | None = None) -> float:
    val = taco()[taco_id][col]
    if val == "":
        if default is None:
            raise ValueError(f"TACO {taco_id} has no {col}")
        return default
    return float(val)


@dataclass(frozen=True)
class Food:
    key: str
    taco_id: int
    name: str  # how people write it in a log, in Portuguese
    unit: str  # singular household unit
    unit_plural: str
    grams: float  # grams per unit
    slots: tuple[str, ...]  # breakfast | lunch | snack | dinner
    qty: tuple[int, int]  # typical units per serving (min, max)
    tags: frozenset[str] = field(default_factory=frozenset)

    def kcal(self, units: float) -> float:
        return units * self.grams * taco_per100(self.taco_id, "kcal") / 100

    def protein(self, units: float) -> float:
        # NA protein (e.g. oils) counts as 0 g
        return units * self.grams * taco_per100(self.taco_id, "proteina_g", 0.0) / 100


def _f(key, tid, name, unit, plural, grams, slots, qty, *tags) -> Food:
    return Food(key, tid, name, unit, plural, grams, tuple(slots.split()), qty, frozenset(tags))


B, L, S, D = "breakfast", "lunch", "snack", "dinner"
# Tags: lactose, peanut, gluten, fish (fish/seafood), egg, meat, sweet, sodium (high-salt).
CATALOG: dict[str, Food] = {
    f.key: f
    for f in [
        # breakfast carbs
        _f(
            "pao_frances",
            53,
            "pão francês",
            "unidade",
            "unidades",
            50,
            f"{B} {S}",
            (1, 2),
            "gluten",
        ),
        _f("pao_integral", 52, "pão integral de forma", "fatia", "fatias", 25, B, (2, 3), "gluten"),
        _f(
            "tapioca",
            551,
            "tapioca com manteiga",
            "unidade",
            "unidades",
            90,
            f"{B} {S}",
            (1, 1),
            "lactose",
        ),
        _f("cuscuz", 533, "cuscuz de milho", "pedaço", "pedaços", 100, f"{B} {D}", (1, 2)),
        _f(
            "pao_de_queijo",
            140,
            "pão de queijo",
            "unidade",
            "unidades",
            40,
            f"{B} {S}",
            (2, 4),
            "lactose",
        ),
        _f(
            "aveia",
            7,
            "aveia em flocos",
            "colher de sopa",
            "colheres de sopa",
            15,
            B,
            (2, 3),
            "gluten",
        ),
        # breakfast proteins / dairy
        _f("ovo", 488, "ovo cozido", "unidade", "unidades", 50, f"{B} {L} {D}", (1, 2), "egg"),
        _f(
            "queijo_minas",
            461,
            "queijo minas frescal",
            "fatia",
            "fatias",
            30,
            f"{B} {S}",
            (1, 2),
            "lactose",
        ),
        _f("iogurte", 448, "iogurte natural", "pote", "potes", 170, f"{B} {S}", (1, 1), "lactose"),
        _f("cafe", 471, "café", "xícara", "xícaras", 50, f"{B} {S}", (1, 2)),
        _f("acucar", 494, "açúcar", "colher de chá", "colheres de chá", 5, B, (1, 2), "sweet"),
        _f(
            "mel", 507, "mel", "colher de sopa", "colheres de sopa", 15, f"{B} {S}", (1, 1), "sweet"
        ),
        # fruit
        _f("banana", 182, "banana prata", "unidade", "unidades", 70, f"{B} {S}", (1, 2)),
        _f("maca", 222, "maçã fuji", "unidade", "unidades", 130, f"{S}", (1, 1)),
        _f("mamao", 226, "mamão papaia", "fatia", "fatias", 100, f"{B}", (1, 2)),
        _f("laranja", 214, "laranja pera", "unidade", "unidades", 140, f"{S}", (1, 2)),
        _f("melancia", 235, "melancia", "fatia", "fatias", 200, f"{S}", (1, 1)),
        _f("uva", 256, "uva itália", "porção", "porções", 100, f"{S}", (1, 1)),
        _f("suco_laranja", 215, "suco de laranja", "copo", "copos", 200, f"{B} {L}", (1, 1)),
        # lunch / dinner base
        _f(
            "arroz", 3, "arroz branco", "colher de sopa", "colheres de sopa", 25, f"{L} {D}", (3, 6)
        ),
        _f(
            "arroz_integral",
            1,
            "arroz integral",
            "colher de sopa",
            "colheres de sopa",
            25,
            f"{L} {D}",
            (3, 5),
        ),
        _f("feijao", 561, "feijão carioca", "concha", "conchas", 80, f"{L} {D}", (1, 2)),
        _f("lentilha", 577, "lentilha", "concha", "conchas", 80, f"{L} {D}", (1, 2)),
        _f("batata", 91, "batata cozida", "unidade", "unidades", 90, f"{L} {D}", (1, 2)),
        _f("mandioca", 129, "mandioca cozida", "pedaço", "pedaços", 100, f"{L} {D}", (1, 1)),
        # proteins
        _f(
            "frango",
            410,
            "peito de frango grelhado",
            "filé",
            "filés",
            100,
            f"{L} {D}",
            (1, 1),
            "meat",
        ),
        _f("patinho", 377, "patinho grelhado", "bife", "bifes", 100, f"{L} {D}", (1, 1), "meat"),
        _f(
            "hamburguer",
            417,
            "hambúrguer grelhado",
            "unidade",
            "unidades",
            90,
            f"{D}",
            (1, 2),
            "meat",
            "sodium",
        ),
        _f("salmao", 317, "salmão grelhado", "posta", "postas", 120, f"{L} {D}", (1, 1), "fish"),
        _f(
            "sardinha",
            318,
            "sardinha assada",
            "unidade",
            "unidades",
            50,
            f"{L} {D}",
            (2, 3),
            "fish",
        ),
        _f(
            "atum",
            277,
            "atum em conserva",
            "colher de sopa",
            "colheres de sopa",
            20,
            f"{L} {D}",
            (2, 4),
            "fish",
            "sodium",
        ),
        # vegetables
        _f("alface", 78, "salada de alface", "prato", "pratos", 30, f"{L} {D}", (1, 1)),
        _f("tomate", 157, "tomate", "unidade", "unidades", 100, f"{L} {D}", (1, 1)),
        _f(
            "cenoura",
            110,
            "cenoura ralada",
            "colher de sopa",
            "colheres de sopa",
            12,
            f"{L} {D}",
            (2, 3),
        ),
        _f("brocolis", 100, "brócolis cozido", "porção", "porções", 60, f"{L} {D}", (1, 1)),
        _f("abobora", 64, "abóbora cozida", "porção", "porções", 80, f"{L} {D}", (1, 1)),
        _f(
            "couve",
            116,
            "couve refogada",
            "colher de sopa",
            "colheres de sopa",
            20,
            f"{L} {D}",
            (2, 3),
        ),
        _f("beterraba", 97, "beterraba cozida", "porção", "porções", 50, f"{L} {D}", (1, 1)),
        _f("quiabo", 147, "quiabo", "porção", "porções", 60, f"{L} {D}", (1, 1)),
        _f("azeite", 260, "azeite", "colher de sopa", "colheres de sopa", 8, f"{L} {D}", (1, 1)),
        # snacks / sweets
        _f(
            "biscoito",
            13,
            "biscoito cream cracker",
            "unidade",
            "unidades",
            6,
            f"{S}",
            (3, 6),
            "gluten",
            "sodium",
        ),
        _f("pacoca", 579, "paçoca", "unidade", "unidades", 20, f"{S}", (1, 2), "peanut", "sweet"),
        _f(
            "amendoim",
            558,
            "amendoim torrado",
            "punhado",
            "punhados",
            30,
            f"{S}",
            (1, 1),
            "peanut",
            "sodium",
        ),
        _f("castanha", 589, "castanha-do-pará", "unidade", "unidades", 4, f"{S}", (2, 4)),
        _f(
            "chocolate",
            495,
            "chocolate ao leite",
            "barra pequena",
            "barras pequenas",
            25,
            f"{S}",
            (1, 1),
            "lactose",
            "sweet",
        ),
        _f(
            "bolo",
            16,
            "bolo de chocolate",
            "fatia",
            "fatias",
            60,
            f"{S}",
            (1, 1),
            "gluten",
            "sweet",
        ),
        _f(
            "refrigerante",
            480,
            "refrigerante de cola",
            "copo",
            "copos",
            200,
            f"{L} {D}",
            (1, 1),
            "sweet",
        ),
    ]
}

# Restriction / allergy / condition -> food tags that must be avoided.
AVOID_TAGS = {
    "lactose_intolerance": {"lactose"},
    "celiac": {"gluten"},
    "vegetarian": {"meat", "fish"},
    "amendoim": {"peanut"},
    "frutos_do_mar": {"fish"},
    "ovo": {"egg"},
    "hipertensao": {"sodium"},
    "diabetes_tipo_1": set(),  # carbs counted, sweets limited (soft)
}


def resolve(name: str) -> Food:
    """Exact match on catalog key or written name."""
    for food in CATALOG.values():
        if name in (food.key, food.name):
            return food
    raise KeyError(name)


HOUSEHOLD_MD = "reference/medidas/medidas_caseiras.md"


def write_household_measures(path) -> None:
    """Reference table: grams per household unit for every catalog food (study convention)."""
    lines = [
        "---",
        "source: Convenção do estudo (pesos médios de medidas caseiras usados nos registros)",
        'title: "Medidas caseiras: gramas por unidade"',
        "---",
        "# Medidas caseiras: gramas por unidade",
        "",
        "Peso em gramas de uma unidade de medida caseira de cada alimento, usado para converter "
        "os registros de refeição em gramas. Calorias: use a TACO (por 100 g).",
        "",
        "| alimento | medida | gramas | alimento na TACO |",
        "|---|---|---|---|",
    ]
    for f in sorted(CATALOG.values(), key=lambda f: f.name):
        lines.append(f"| {f.name} | 1 {f.unit} | {f.grams:g} | {taco()[f.taco_id]['descricao']} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
