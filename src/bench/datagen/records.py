"""Render persona records from the ledger."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

from bench.datagen.personas import GOAL_PT, LABEL_PT
from bench.llm import LLM
from bench.nutrition import CATALOG

SLOT_PT = {
    "breakfast": "Café da manhã",
    "lunch": "Almoço",
    "snack": "Lanche da tarde",
    "dinner": "Jantar",
}
WEEKDAY_PT = [
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
]
ALLERGY_PT = {"amendoim": "amendoim", "frutos_do_mar": "frutos do mar", "ovo": "ovo"}


def br_date(ds: str) -> str:
    d = date.fromisoformat(ds)
    return f"{d.day:02d}/{d.month:02d}/{d.year}"


def frontmatter(pid: str, ds: str, kind: str) -> str:
    return f"---\npid: {pid}\ndate: {ds}\nkind: {kind}\n---\n"


def typo(word: str, rng: random.Random) -> str:
    letters = [i for i in range(len(word) - 1) if word[i].isalpha() and word[i + 1].isalpha()]
    if not letters:
        return word
    i = rng.choice(letters)
    return word[:i] + word[i + 1] + word[i] + word[i + 2 :]


def item_line(item: dict, rng: random.Random) -> str:
    food = CATALOG[item["food"]]
    name = typo(food.name, rng) if rng.random() < 0.05 else food.name
    if item.get("vague"):
        return f"- um pouco de {name}"
    qty = item.get("written_qty", item["qty"])
    unit = food.unit if qty == 1 else food.unit_plural
    return f"- {qty} {unit} de {name}"


def render_meals(pid: str, ds: str, meals: list[dict], rng: random.Random) -> str:
    d = date.fromisoformat(ds)
    out = [
        frontmatter(pid, ds, "meals"),
        f"# Refeições de {br_date(ds)} ({WEEKDAY_PT[d.weekday()]})",
    ]
    for m in meals:
        time = f" ({m['time']})" if rng.random() > 0.15 else ""
        out.append(f"\n## {SLOT_PT[m['slot']]}{time}")
        out += [item_line(i, rng) for i in m["items"]]
    return "\n".join(out) + "\n"


def render_weighin(pid: str, rec: dict) -> str:
    weight = f"{rec['weight_kg']:.1f}".replace(".", ",")
    body = f"# Pesagem de {br_date(rec['date'])}\n\nPeso: {weight} kg"
    if rec.get("waist_cm"):
        body += f"\nCintura: {rec['waist_cm']:.1f} cm".replace(".", ",")
    return frontmatter(pid, rec["date"], "weighin") + body + "\n"


def correction_text(ev: dict) -> str:
    food = CATALOG[ev["food"]]
    unit = food.unit if ev["right"] == 1 else food.unit_plural
    meal = SLOT_PT[ev["meal"]].lower()
    right, wrong = ev["right"], ev["wrong"]
    return f"correção: no {meal} de ontem foram {right} {unit} de {food.name}, não {wrong}."


def requirements(rec: dict, state: dict, prev: dict | None = None) -> tuple[dict, list]:
    """Facts the text must convey, and strings that must appear (validated)."""
    facts, must, prev = {}, [], prev or {}
    for ev in rec.get("events", []):
        t = ev["type"]
        if t == "target_change":
            old = prev.get("kcal_target")
            facts["mudanca_de_meta"] = (
                f"nesta consulta a meta diária foi ALTERADA de {old} para {ev['value']} kcal"
            )
            must += [str(ev["value"]), str(old)]
        elif t == "goal_change":
            old_goal, old_kcal = prev.get("goal"), prev.get("kcal_target")
            facts["mudanca_de_objetivo"] = (
                f"nesta consulta o objetivo foi ALTERADO de {GOAL_PT[old_goal]} para "
                f"{GOAL_PT[ev['value']]}, e a meta diária de {old_kcal} para "
                f"{ev['kcal_target']} kcal"
            )
            must += [str(ev["kcal_target"]), str(old_kcal), GOAL_PT[ev["value"]].split()[0]]
        elif t == "new_condition":
            facts["novo_diagnostico"] = LABEL_PT[ev["value"]]
            must.append(LABEL_PT[ev["value"]].split()[0])
        elif t == "new_allergy":
            facts["alergia_descoberta"] = ALLERGY_PT[ev["value"]]
            must.append(ALLERGY_PT[ev["value"]])
        elif t == "preference_flip":
            verb = "passou a gostar de" if ev["to"] == "likes" else "enjoou de"
            facts["mudanca_de_preferencia"] = f"{verb} {CATALOG[ev['food']].name}"
            must.append(CATALOG[ev["food"]].name.split()[0])
        elif t == "travel_week":
            facts["viagem"] = f"vai viajar de {br_date(ev['date'])} a {br_date(ev['until'])}"
            must.append(("viag", "viaj"))
        elif t == "plateau_complaint":
            facts["queixa"] = "o peso não muda há cerca de duas semanas"
        elif t == "filler":
            facts["tema"] = "mensagem curta do dia a dia, sem informações novas sobre dieta"
    if rec["kind"] == "consult":
        facts["peso_atual_kg"] = state["weight_kg"]
        facts["objetivo_atual"] = GOAL_PT[state["goal"]]
        facts["meta_atual_kcal"] = state["kcal_target"]
        if not prev:
            facts["observacao"] = "primeira consulta: meta e objetivo definidos hoje"
        elif not any(k.startswith("mudanca_de_") for k in facts):
            facts["observacao"] = "a meta e o objetivo não mudaram nesta consulta"
        must.append(str(state["kcal_target"]))
    return facts, must


SYSTEM = (
    "Você gera registros fictícios em português do Brasil para um estudo sobre assistentes de "
    "nutrição. Escreva somente o corpo do registro, sem títulos com datas e sem markdown "
    "elaborado. Use exatamente os números fornecidos e não invente alergias, doenças, metas, "
    "prazos, exames ou outros números que não estejam nos fatos. Quando os fatos disserem que "
    "algo foi alterado, deixe claro o valor anterior e o novo."
)


def prompt(rec: dict, persona: dict, facts: dict) -> list[dict]:
    if rec["kind"] == "consult":
        task = (
            f"Escreva as anotações de uma nutricionista após a consulta de {br_date(rec['date'])} "
            f"com {persona['name']} ({persona['age']} anos). 80 a 150 palavras, tom clínico. "
            "Inclua todos os fatos abaixo."
        )
    else:
        task = (
            f"Escreva uma mensagem curta de chat que {persona['name']} enviou ao app de nutrição "
            f"em {br_date(rec['date'])}. 1 a 3 frases, informal, pode ter erros de digitação "
            "leves. Inclua todos os fatos abaixo."
        )
    user = f"{task}\n\nFatos:\n{json.dumps(facts, ensure_ascii=False, indent=1)}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def mock_text(messages, tools) -> str:
    """Deterministic stand-in for the datagen LLM: echoes the facts as plain sentences."""
    facts = json.loads(messages[-1]["content"].split("Fatos:\n", 1)[1])
    return " ".join(f"{k.replace('_', ' ')}: {v}." for k, v in facts.items())


def write_llm_record(
    llm: LLM, persona: dict, rec: dict, state: dict, out: Path, prev: dict | None = None
) -> str:
    facts, must = requirements(rec, state, prev)
    meta = {"stage": "datagen", "pid": persona["pid"], "record": out.name}
    msgs = prompt(rec, persona, facts)

    def missing_in(text: str) -> list:  # an entry may be a tuple of accepted alternatives
        alts = [m if isinstance(m, tuple) else (m,) for m in must]
        return [a[0] for a in alts if not any(x.lower() in text.lower() for x in a)]

    for attempt in range(3):
        text = llm.complete(msgs, max_tokens=400, metadata={**meta, "attempt": attempt}).text
        missing = missing_in(text)
        if not missing:
            break
        if attempt == 2:
            raise ValueError(f"{out}: generated text misses required facts {missing}")
        # temperature is 0: repeat with explicit feedback, otherwise the output is identical
        msgs = [
            *msgs,
            {"role": "assistant", "content": text},
            {
                "role": "user",
                "content": ("Reescreva incluindo literalmente estes termos: " + ", ".join(missing)),
            },
        ]
    out.write_text(
        frontmatter(persona["pid"], rec["date"], rec["kind"]) + text.strip() + "\n",
        encoding="utf-8",
    )
    return text


def state_at(ledger: dict, ds: str) -> dict:
    def cur(attr):
        vals = [
            f["value"]
            for f in ledger["facts"]
            if f["attribute"] == attr
            and f["valid_from"] <= ds
            and (f["valid_to"] is None or ds < f["valid_to"])
        ]
        return vals[-1] if vals else None

    return {"kcal_target": cur("kcal_target"), "goal": cur("goal"), "weight_kg": cur("weight_kg")}


def render_all(
    persona: dict, ledger: dict, out_dir: Path, llm: LLM, seed: int, workers: int = 8
) -> list[Path]:
    rng = random.Random(f"records-{seed}-{persona['pid']}")
    rec_dir = out_dir / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)
    pid, written, jobs = persona["pid"], [], []
    for rec in ledger["records"]:
        path = rec_dir / f"{rec['date']}_{rec['kind']}.md"
        written.append(path)
        if rec["kind"] == "meals":
            path.write_text(
                render_meals(pid, rec["date"], ledger["meals"][rec["date"]], rng), encoding="utf-8"
            )
        elif rec["kind"] == "weighin":
            path.write_text(render_weighin(pid, rec), encoding="utf-8")
        elif rec["kind"] == "chat" and all(e["type"] == "corrected_entry" for e in rec["events"]):
            text = " ".join(correction_text(e) for e in rec["events"])
            path.write_text(frontmatter(pid, rec["date"], "chat") + text + "\n", encoding="utf-8")
        else:
            corrections = [e for e in rec.get("events", []) if e["type"] == "corrected_entry"]
            rest = {**rec, "events": [e for e in rec.get("events", []) if e not in corrections]}
            jobs.append((rest, path, corrections))

    def run(job):
        rec, path, corrections = job
        day_before = str(date.fromisoformat(rec["date"]) - timedelta(1))
        prev = state_at(ledger, day_before) if day_before >= ledger["daily"][0]["date"] else {}
        write_llm_record(llm, persona, rec, state_at(ledger, rec["date"]), path, prev)
        if corrections:  # keep correction sentences exact: append the template text
            with path.open("a", encoding="utf-8") as f:
                f.write(" ".join(correction_text(e) for e in corrections) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, jobs))
    return written
