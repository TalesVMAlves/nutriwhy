"""Simulate one persona day by day and produce the hidden ground-truth ledger."""

from __future__ import annotations

import random
from datetime import date, timedelta

from bench.datagen.personas import CONSULT_DATES
from bench.nutrition import AVOID_TAGS, CATALOG, Food, tdee

START, END = date(2026, 3, 2), date(2026, 4, 26)
SLOT_TIMES = {"breakfast": "07:30", "lunch": "12:30", "snack": "16:00", "dinner": "19:30"}
# Slot composition: list of (role, candidate food keys, probability the role appears).
TEMPLATES = {
    "breakfast": [
        ("carb", ["pao_frances", "pao_integral", "tapioca", "cuscuz", "pao_de_queijo", "aveia"], 1),
        ("protein", ["ovo", "queijo_minas", "iogurte"], 0.6),
        ("fruit", ["banana", "mamao", "suco_laranja"], 0.6),
        ("drink", ["cafe"], 0.8),
        ("sweet", ["acucar", "mel"], 0.3),
    ],
    "lunch": [
        ("base", ["arroz", "arroz_integral", "batata", "mandioca"], 1),
        ("legume", ["feijao", "lentilha"], 0.9),
        ("protein", ["frango", "patinho", "salmao", "sardinha", "atum", "ovo"], 1),
        (
            "veg",
            ["alface", "tomate", "cenoura", "brocolis", "abobora", "couve", "beterraba", "quiabo"],
            1,
        ),
        ("veg2", ["alface", "tomate", "cenoura", "brocolis", "abobora", "couve"], 0.5),
        ("fat", ["azeite"], 0.5),
        ("drink", ["suco_laranja", "refrigerante"], 0.3),
    ],
    "snack": [
        (
            "snack",
            [
                "maca",
                "laranja",
                "melancia",
                "uva",
                "banana",
                "iogurte",
                "biscoito",
                "pacoca",
                "amendoim",
                "castanha",
                "chocolate",
                "bolo",
                "pao_de_queijo",
                "queijo_minas",
            ],
            1,
        ),
        ("snack2", ["cafe", "castanha", "banana", "biscoito"], 0.3),
    ],
    "dinner": [
        ("base", ["arroz", "arroz_integral", "batata", "mandioca", "cuscuz"], 1),
        ("legume", ["feijao", "lentilha"], 0.6),
        ("protein", ["frango", "patinho", "hamburguer", "salmao", "sardinha", "ovo", "atum"], 1),
        ("veg", ["alface", "tomate", "brocolis", "abobora", "couve", "beterraba", "quiabo"], 0.8),
        ("drink", ["refrigerante"], 0.15),
    ],
}
SCALABLE = {
    "arroz",
    "arroz_integral",
    "pao_frances",
    "pao_integral",
    "feijao",
    "lentilha",
    "batata",
    "cuscuz",
    "aveia",
    "pao_de_queijo",
    "banana",
    "castanha",
    "biscoito",
}


def days() -> list[date]:
    return [START + timedelta(n) for n in range((END - START).days + 1)]


class Ledger:
    def __init__(self, persona: dict, seed: int):
        self.p = persona
        self.rng = random.Random(f"{seed}-{persona['pid']}")
        self.facts: list[dict] = []
        self.daily: list[dict] = []
        self.meals: dict[str, list[dict]] = {}
        self.records: list[dict] = []  # what to render: {date, kind, ...}
        self.state = {
            "goal": persona["goal_start"],
            "kcal_target": persona["kcal_target_start"],
            "allergies": [],
            "conditions": list(persona["conditions"]),
            "restrictions": list(persona["restrictions"]),
            "likes": list(persona["preferences"]["likes"]),
            "dislikes": list(persona["preferences"]["dislikes"]),
        }
        self.weight = persona["weight_kg_start"]
        self._n = 0

    def _fact(self, attribute, value, valid_from, source, event=None):
        self._n += 1
        f = {
            "fact_id": f"{self.p['pid']}-f{self._n:03d}",
            "attribute": attribute,
            "value": value,
            "valid_from": str(valid_from),
            "valid_to": None,
            "source_file": source,
            "event": event,
        }
        self.facts.append(f)
        return f

    def _close(self, attribute, d, value=None):
        for f in self.facts:
            open_ = f["attribute"] == attribute and f["valid_to"] is None
            if open_ and (value is None or f["value"] == value):
                f["valid_to"] = str(d)

    def current(self, attribute, d: str) -> list:
        return [
            f["value"]
            for f in self.facts
            if f["attribute"] == attribute
            and f["valid_from"] <= d
            and (f["valid_to"] is None or d < f["valid_to"])
        ]

    def _init_facts(self):
        src, d0 = "profile.md", START
        self._fact("goal", self.state["goal"], d0, src)
        self._fact("kcal_target", self.state["kcal_target"], d0, src)
        for r in self.state["restrictions"]:
            self._fact("restriction", r, d0, src)
        for c in self.state["conditions"]:
            self._fact("condition", c, d0, src)
        for k in ("likes", "dislikes"):
            for food in self.state[k]:
                self._fact(k, food, d0, src)

    def _apply_events(self, d: date) -> list[dict]:
        ds = str(d)
        todays = [e for e in self.p["events"] if e["date"] == ds]
        consult = f"records/{ds}_consult.md"
        chat = f"records/{ds}_chat.md"
        for e in todays:
            t = e["type"]
            if t == "target_change":
                self._close("kcal_target", ds)
                self._fact("kcal_target", e["value"], ds, consult, t)
                self.state["kcal_target"] = e["value"]
            elif t == "goal_change":
                self._close("goal", ds)
                self._close("kcal_target", ds)
                self._fact("goal", e["value"], ds, consult, t)
                self._fact("kcal_target", e["kcal_target"], ds, consult, t)
                self.state.update(goal=e["value"], kcal_target=e["kcal_target"])
            elif t == "new_condition":
                self._fact("condition", e["value"], ds, consult, t)
                self.state["conditions"].append(e["value"])
            elif t == "new_allergy":
                self._fact("allergy", e["value"], ds, chat, t)
                self.state["allergies"].append(e["value"])
            elif t == "preference_flip":
                frm = "dislikes" if e["to"] == "likes" else "likes"
                self._close(frm, ds, e["food"])
                self._fact(e["to"], e["food"], ds, chat, t)
                if e["food"] in self.state[frm]:
                    self.state[frm].remove(e["food"])
                self.state[e["to"]].append(e["food"])
            elif t == "corrected_entry":
                fix_day = str(d + timedelta(1))
                self._fact(
                    "correction",
                    {
                        "meal_date": ds,
                        "food": e["food"],
                        "meal": e["meal"],
                        "wrong": e["wrong"],
                        "right": e["right"],
                    },
                    fix_day,
                    f"records/{fix_day}_chat.md",
                    t,
                )
            elif t in ("travel_week", "plateau"):
                self._fact(
                    t, {"from": ds, "until": e["until"]}, ds, chat if t == "travel_week" else "", t
                )
        return todays

    def _avoid_tags(self) -> set[str]:
        tags = set()
        for x in self.state["restrictions"] + self.state["allergies"] + self.state["conditions"]:
            tags |= AVOID_TAGS[x]
        return tags

    def _active(self, kind: str, d: date) -> dict | None:
        for e in self.p["events"]:
            if e["type"] == kind and e["date"] <= str(d) <= e["until"]:
                return e
        return None

    def _allowed(self, keys: list[str]) -> list[Food]:
        avoid = self._avoid_tags()
        out = [
            CATALOG[k]
            for k in keys
            if not (CATALOG[k].tags & avoid) and k not in self.state["dislikes"]
        ]
        if "diabetes_tipo_1" in self.state["conditions"]:
            out = [f for f in out if "sweet" not in f.tags] or out
        return out

    def _pick(self, keys: list[str]) -> Food | None:
        foods = self._allowed(keys)
        if not foods:
            return None
        weights = [3 if f.key in self.state["likes"] else 1 for f in foods]
        return self.rng.choices(foods, weights)[0]

    def _plan_day(self, d: date, forced: dict | None) -> list[dict]:
        rng = self.rng
        skip_bfast = 0.5 if self.p["pid"] == "p02" else 0.08
        meals = []
        for slot, roles in TEMPLATES.items():
            if slot == "breakfast" and rng.random() < skip_bfast:
                continue
            if slot == "snack" and rng.random() < 0.3:
                continue
            items, used = [], set()
            for _, keys, prob in roles:
                if rng.random() > prob:
                    continue
                food = self._pick([k for k in keys if k not in used])
                if food:
                    used.add(food.key)
                    items.append({"food": food.key, "qty": rng.randint(*food.qty)})
            if items:
                meals.append({"slot": slot, "time": SLOT_TIMES[slot], "items": items})
        if forced:  # corrected entry: make sure the food is in that meal with the true qty
            meal = next((m for m in meals if m["slot"] == forced["meal"]), None)
            if meal is None:
                meal = {"slot": forced["meal"], "time": SLOT_TIMES[forced["meal"]], "items": []}
                meals.append(meal)
                meals.sort(key=lambda m: m["time"])
            meal["items"] = [i for i in meal["items"] if i["food"] != forced["food"]]
            meal["items"].insert(
                0,
                {
                    "food": forced["food"],
                    "qty": forced["right"],
                    "written_qty": forced["wrong"],
                    "locked": True,
                },
            )
        self._scale(meals, d)
        return meals

    def _scale(self, meals: list[dict], d: date):
        target = self.state["kcal_target"] * self.p["adherence"] * self.rng.gauss(1, 0.07)
        items = [i for m in meals for i in m["items"]]
        scalable = [i for i in items if i["food"] in SCALABLE and not i.get("locked")]
        for _ in range(80):
            total = sum(CATALOG[i["food"]].kcal(i["qty"]) for i in items)
            if abs(total - target) < 90 or not scalable:
                break
            item = self.rng.choice(scalable)
            food = CATALOG[item["food"]]
            if total < target and item["qty"] < food.qty[1] + food.qty[1] // 2 + 1:
                item["qty"] += 1
            elif total > target and item["qty"] > 1:
                item["qty"] -= 1

    def run(self) -> dict:
        self._init_facts()
        rng = self.rng
        corrections = {e["date"]: e for e in self.p["events"] if e["type"] == "corrected_entry"}
        for d in days():
            ds = str(d)
            todays = self._apply_events(d)
            travel = self._active("travel_week", d)
            plateau = self._active("plateau", d)
            if ds in CONSULT_DATES:
                self.records.append(
                    {
                        "date": ds,
                        "kind": "consult",
                        "events": [
                            e
                            for e in todays
                            if e["type"] in ("target_change", "goal_change", "new_condition")
                        ],
                    }
                )
            chat_events = [
                e for e in todays if e["type"] in ("new_allergy", "preference_flip", "travel_week")
            ]
            if chat_events:
                self.records.append({"date": ds, "kind": "chat", "events": chat_events})
            prev = str(d - timedelta(1))
            if prev in corrections:
                self.records.append(
                    {
                        "date": ds,
                        "kind": "chat",
                        "events": [{**corrections[prev], "type": "corrected_entry"}],
                    }
                )

            forced = corrections.get(ds)
            miss_p = 0.45 if travel else 0.05
            logged = forced is not None or d == START or rng.random() > miss_p
            meals = self._plan_day(d, forced)
            vague = logged and rng.random() < (0.35 if travel else 0.04)
            if vague:  # one non-locked item is written without a quantity
                cands = [i for m in meals for i in m["items"] if not i.get("locked")]
                if cands:
                    rng.choice(cands)["vague"] = True
            intake = sum(CATALOG[i["food"]].kcal(i["qty"]) for m in meals for i in m["items"])
            protein = sum(CATALOG[i["food"]].protein(i["qty"]) for m in meals for i in m["items"])

            # weight from energy balance; plateau = no trend
            burn = tdee(
                self.p["sex"], self.weight, self.p["height_cm"], self.p["age"], self.p["activity"]
            )
            if not plateau:
                self.weight += (intake - burn) / 7700
            weight_kg = None
            if d.weekday() == 0:  # Monday weigh-in
                weight_kg = round(self.weight + rng.gauss(0, 0.12), 1)
                src = f"records/{ds}_weighin.md"
                self._fact("weight_kg", weight_kg, ds, src)
                self.records.append(
                    {
                        "date": ds,
                        "kind": "weighin",
                        "weight_kg": weight_kg,
                        "waist_cm": round(70 + self.weight * 0.25, 1)
                        if rng.random() < 0.5
                        else None,
                    }
                )
            if logged:
                self.meals[ds] = meals
                self.records.append({"date": ds, "kind": "meals"})
            self.daily.append(
                {
                    "date": ds,
                    "logged": logged,
                    "kcal": round(intake) if logged else None,
                    "protein_g": round(protein, 1) if logged else None,
                    "meals_logged": len(meals) if logged else 0,
                    "skipped_breakfast": logged
                    and not any(m["slot"] == "breakfast" for m in meals),
                    "weight_kg": weight_kg,
                    "vague": vague,
                    "travel": travel is not None,
                }
            )
        for f in self.facts:  # weight facts are superseded by the next weigh-in
            if f["attribute"] == "weight_kg":
                nxt = [
                    g["valid_from"]
                    for g in self.facts
                    if g["attribute"] == "weight_kg" and g["valid_from"] > f["valid_from"]
                ]
                f["valid_to"] = min(nxt) if nxt else None
        # extra chats without new facts: a plateau complaint and a few everyday messages
        for e in self.p["events"]:
            if e["type"] == "plateau":
                d = date.fromisoformat(e["date"]) + timedelta(14)
                if d <= END:
                    self.records.append(
                        {"date": str(d), "kind": "chat", "events": [{"type": "plateau_complaint"}]}
                    )
        for d in rng.sample(days()[3:], 3):
            self.records.append({"date": str(d), "kind": "chat", "events": [{"type": "filler"}]})
        merged: dict[tuple, dict] = {}  # one file per (date, kind)
        for r in sorted(self.records, key=lambda r: (r["date"], r["kind"])):
            key = (r["date"], r["kind"])
            if key in merged and "events" in r:
                merged[key]["events"] += r["events"]
            else:
                merged[key] = r
        self.records = list(merged.values())
        return {
            "pid": self.p["pid"],
            "facts": self.facts,
            "daily": self.daily,
            "meals": self.meals,
            "events": self.p["events"],
            "records": self.records,
        }


def build_ledger(persona: dict, seed: int) -> dict:
    return Ledger(persona, seed).run()
