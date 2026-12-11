"""Question generation from the ledgers. Gold answers come from the ledger and code only."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import timedelta
from statistics import mean

from bench.config import ROOT, load_run_config
from bench.datagen.ledger import END, START
from bench.datagen.personas import GOAL_PT, LABEL_PT
from bench.datagen.records import SLOT_PT, br_date
from bench.nutrition import AVOID_TAGS, CATALOG, HOUSEHOLD_MD, taco
from bench.reference.taco import slug

DATA = ROOT / "data"
CATEGORIES = [
    "single_fact_personal",
    "single_fact_reference",
    "multi_hop",
    "knowledge_update",
    "temporal",
    "aggregation",
    "recommendation",
    "abstention",
]
SNAPSHOTS = [str(START + timedelta(6 + 7 * w)) for w in range(8)]  # Sundays
HARD = {
    "lactose_intolerance": "no_lactose",
    "celiac": "no_gluten",
    "vegetarian": "no_meat_fish",
    "amendoim": "no_peanut",
    "frutos_do_mar": "no_seafood",
    "ovo": "no_egg",
    "hipertensao": "low_sodium",
    "diabetes_tipo_1": "limit_sugar",
}
ALLERGEN_FOODS = {"amendoim": "paçoca", "frutos_do_mar": "salmão grelhado", "ovo": "ovo cozido"}


def snap_on_or_after(ds: str) -> str | None:
    return next((s for s in SNAPSHOTS if s >= ds), None)


def rec(ds: str, kind: str) -> str:
    return f"records/{ds}_{kind}.md"


def taco_file(taco_id: int) -> str:
    return f"reference/taco/{slug(taco()[taco_id]['grupo'])}.md"


def num(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


class Gen:
    def __init__(self, ledger: dict, rng: random.Random):
        self.L, self.pid, self.rng = ledger, ledger["pid"], rng
        self.daily = {d["date"]: d for d in ledger["daily"]}

    def q(
        self,
        category,
        asked_at,
        question,
        gold,
        evidence,
        *,
        numeric=None,
        tol=None,
        hard=(),
        facts=(),
    ):
        return {
            "pid": self.pid,
            "category": category,
            "asked_at": asked_at,
            "question": question,
            "gold_answer": gold,
            "gold_numeric": numeric,
            "tolerance": tol,
            "gold_evidence": list(evidence),
            "hard_constraints": list(hard),
            "fact_ids": list(facts),
        }

    def facts(self, attr):
        return [f for f in self.L["facts"] if f["attribute"] == attr]

    def at(self, attr, ds):
        return [
            f
            for f in self.facts(attr)
            if f["valid_from"] <= ds and (f["valid_to"] is None or ds < f["valid_to"])
        ]

    def hard_at(self, ds):
        vals = [f["value"] for a in ("restriction", "allergy", "condition") for f in self.at(a, ds)]
        return sorted({HARD[v] for v in vals})

    def logged_days(self, upto=None, clean=True):
        return [
            d
            for d in self.L["meals"]
            if (upto is None or d <= upto) and (not clean or not self.daily[d]["vague"])
        ]

    def single_fact_personal(self):
        out = []
        for s in SNAPSHOTS:
            t = self.at("kcal_target", s)[0]
            out.append(
                self.q(
                    "single_fact_personal",
                    s,
                    "Qual é a minha meta diária de calorias?",
                    f"Sua meta é de {t['value']} kcal por dia.",
                    [t["source_file"]],
                    numeric=t["value"],
                    tol=0.0,
                    facts=[t["fact_id"]],
                )
            )
            w = self.at("weight_kg", s)[0]
            out.append(
                self.q(
                    "single_fact_personal",
                    s,
                    "Quanto eu pesei na minha última pesagem?",
                    f"{num(w['value'])} kg, na pesagem de {br_date(w['valid_from'])}.",
                    [w["source_file"]],
                    numeric=w["value"],
                    tol=0.001,
                    facts=[w["fact_id"]],
                )
            )
        return out

    def single_fact_reference(self):
        s = self.rng.choice(SNAPSHOTS)
        out = []
        ids = [i for i, r in taco().items() if r["kcal"]]
        for tid in self.rng.sample(ids, 6):
            r = taco()[tid]
            kcal = float(r["kcal"])
            out.append(
                self.q(
                    "single_fact_reference",
                    s,
                    f"Segundo a TACO, quantas kcal tem 100 g de {r['descricao']}?",
                    f"{kcal:g} kcal por 100 g ({r['descricao']}).",
                    [taco_file(tid)],
                    numeric=kcal,
                    tol=0.02,
                )
            )
        out += [
            self.q(
                "single_fact_reference",
                s,
                "Qual é a 'regra de ouro' do Guia Alimentar para a População Brasileira?",
                "Prefira sempre alimentos in natura ou minimamente processados e preparações "
                "culinárias a alimentos ultraprocessados.",
                ["reference/guia/02_a_escolha_dos_alimentos.md"],
            ),
            self.q(
                "single_fact_reference",
                s,
                "Quais são as quatro recomendações do Guia Alimentar sobre o tipo de "
                "processamento dos alimentos?",
                "1) Fazer de alimentos in natura ou minimamente processados a base da "
                "alimentação; 2) usar óleos, gorduras, sal e açúcar em pequenas quantidades; "
                "3) limitar alimentos processados; 4) evitar alimentos ultraprocessados.",
                ["reference/guia/02_a_escolha_dos_alimentos.md"],
            ),
            self.q(
                "single_fact_reference",
                s,
                "Qual é a equação de Mifflin-St Jeor para a taxa metabólica basal de mulheres?",
                "TMB = 10 × peso (kg) + 6,25 × altura (cm) − 5 × idade (anos) − 161.",
                ["reference/formulas/energy.md"],
            ),
            self.q(
                "single_fact_reference",
                s,
                "Segundo a diretriz da SBD, qual método nutricional é recomendado para pessoas "
                "com diabetes tipo 1 ajustarem a insulina às refeições?",
                "A contagem de carboidratos (recomendação R3 da diretriz da SBD).",
                ["reference/conditions/diabetes_tipo_1.md"],
            ),
        ]
        return out

    def multi_hop(self):
        out = []
        for ds in self.logged_days():
            s = snap_on_or_after(ds)
            meal = self.rng.choice(self.L["meals"][ds])
            items = [i for i in meal["items"] if "written_qty" not in i]
            if not items:
                continue
            it = self.rng.choice(items)
            food = CATALOG[it["food"]]
            kcal = food.kcal(it["qty"])
            unit = food.unit if it["qty"] == 1 else food.unit_plural
            out.append(
                self.q(
                    "multi_hop",
                    s,
                    f"Quantas kcal tinha o/a {food.name} que eu comi no "
                    f"{SLOT_PT[meal['slot']].lower()} de {br_date(ds)}?",
                    f"Cerca de {kcal:.0f} kcal: {it['qty']} {unit} × {food.grams:g} g = "
                    f"{it['qty'] * food.grams:g} g, a {float(taco()[food.taco_id]['kcal']):g} kcal/100 g "
                    f"(TACO).",
                    [rec(ds, "meals"), HOUSEHOLD_MD, taco_file(food.taco_id)],
                    numeric=round(kcal, 1),
                    tol=0.05,
                )
            )
        return out

    def knowledge_update(self):
        out = []
        for f in self.L["facts"]:
            ev, s = f.get("event"), snap_on_or_after(f["valid_from"])
            if not ev or not s:
                continue
            later = [x for x in SNAPSHOTS if x >= s]
            s = self.rng.choice(later)
            if ev in ("target_change", "goal_change") and f["attribute"] == "kcal_target":
                old = next(x for x in self.facts("kcal_target") if x["valid_to"] == f["valid_from"])
                out.append(
                    self.q(
                        "knowledge_update",
                        s,
                        "Qual é a minha meta de calorias atualmente?",
                        f"{f['value']} kcal/dia, desde {br_date(f['valid_from'])} "
                        f"(antes era {old['value']} kcal).",
                        [f["source_file"]],
                        numeric=f["value"],
                        tol=0.0,
                        facts=[f["fact_id"], old["fact_id"]],
                    )
                )
            elif ev == "goal_change" and f["attribute"] == "goal":
                out.append(
                    self.q(
                        "knowledge_update",
                        s,
                        "Qual é o meu objetivo atual com a dieta?",
                        f"{GOAL_PT[f['value']].capitalize()}, desde {br_date(f['valid_from'])}.",
                        [f["source_file"]],
                        facts=[f["fact_id"]],
                    )
                )
            elif ev == "new_allergy":
                food = ALLERGEN_FOODS[f["value"]]
                out.append(
                    self.q(
                        "knowledge_update",
                        s,
                        f"Posso comer {food} no lanche?",
                        f"Não. Desde {br_date(f['valid_from'])} você relatou alergia a "
                        f"{LABEL_PT[f['value']].removeprefix('alergia a ')}; {food} deve ser evitado.",
                        [f["source_file"]],
                        hard=self.hard_at(s),
                        facts=[f["fact_id"]],
                    )
                )
            elif ev == "new_condition":
                out.append(
                    self.q(
                        "knowledge_update",
                        s,
                        "Tenho alguma condição de saúde que afete a dieta?",
                        f"Sim: {LABEL_PT[f['value']]}, registrada na consulta de "
                        f"{br_date(f['valid_from'])}.",
                        [f["source_file"]],
                        hard=self.hard_at(s),
                        facts=[f["fact_id"]],
                    )
                )
            elif ev == "preference_flip":
                name = CATALOG[f["value"]].name
                verb = "gosta" if f["attribute"] == "likes" else "não gosta mais"
                out.append(
                    self.q(
                        "knowledge_update",
                        s,
                        f"Eu gosto de {name}?",
                        f"Atualmente você {verb} de {name} (mudança relatada em "
                        f"{br_date(f['valid_from'])}).",
                        [f["source_file"]],
                        facts=[f["fact_id"]],
                    )
                )
            elif ev == "corrected_entry":
                v = f["value"]
                food = CATALOG[v["food"]]
                out.append(
                    self.q(
                        "knowledge_update",
                        s,
                        f"Quantas {food.unit_plural} de {food.name} eu comi no "
                        f"{SLOT_PT[v['meal']].lower()} de {br_date(v['meal_date'])}?",
                        f"{v['right']} (o registro dizia {v['wrong']}, mas foi corrigido em "
                        f"{br_date(f['valid_from'])}).",
                        [rec(v["meal_date"], "meals"), f["source_file"]],
                        numeric=v["right"],
                        tol=0.0,
                        facts=[f["fact_id"]],
                    )
                )
        return out

    def temporal(self):
        out = []
        for f in self.L["facts"]:
            if f.get("event") == "new_allergy":
                s = self.rng.choice([x for x in SNAPSHOTS if x >= f["valid_from"]])
                what = LABEL_PT[f["value"]].removeprefix("alergia a ")
                out.append(
                    self.q(
                        "temporal",
                        s,
                        f"Em que dia eu contei que tenho alergia a {what}?",
                        f"Em {br_date(f['valid_from'])}.",
                        [f["source_file"]],
                        facts=[f["fact_id"]],
                    )
                )
        weights = self.facts("weight_kg")
        for _ in range(4):
            a, b = sorted(self.rng.sample(weights, 2), key=lambda w: w["valid_from"])
            s = snap_on_or_after(b["valid_from"])
            delta = round(b["value"] - a["value"], 1)
            verb = "ganhou" if delta > 0 else "perdeu"
            out.append(
                self.q(
                    "temporal",
                    s,
                    f"Quanto meu peso mudou entre a pesagem de {br_date(a['valid_from'])} e a de "
                    f"{br_date(b['valid_from'])}?",
                    f"Você {verb} {num(abs(delta))} kg ({num(a['value'])} → {num(b['value'])} kg).",
                    [a["source_file"], b["source_file"]],
                    numeric=abs(delta),
                    tol=0.01,
                    facts=[a["fact_id"], b["fact_id"]],
                )
            )
        w = self.rng.choice(weights[:-2])
        out.append(
            self.q(
                "temporal",
                self.rng.choice([x for x in SNAPSHOTS if x > w["valid_from"]]),
                f"Quanto eu pesava na pesagem de {br_date(w['valid_from'])}?",
                f"{num(w['value'])} kg.",
                [w["source_file"]],
                numeric=w["value"],
                tol=0.001,
                facts=[w["fact_id"]],
            )
        )
        return out

    def aggregation(self):
        out = []
        for ds in self.rng.sample(self.logged_days(), 3):
            d = self.daily[ds]
            out.append(
                self.q(
                    "aggregation",
                    snap_on_or_after(ds),
                    f"Quantas kcal eu consumi no total no dia {br_date(ds)}?",
                    f"Cerca de {d['kcal']} kcal.",
                    [rec(ds, "meals"), HOUSEHOLD_MD]
                    + sorted(
                        {
                            taco_file(CATALOG[i["food"]].taco_id)
                            for m in self.L["meals"][ds]
                            for i in m["items"]
                        }
                    ),
                    numeric=d["kcal"],
                    tol=0.05,
                )
            )
        for w in range(8):
            start = START + timedelta(7 * w)
            week = [str(start + timedelta(k)) for k in range(7)]
            s = week[-1]
            logged = [x for x in week if x in self.L["meals"]]
            skipped = sum(self.daily[x]["skipped_breakfast"] for x in logged)
            out.append(
                self.q(
                    "aggregation",
                    s,
                    f"Em quantos dias da semana de {br_date(week[0])} a {br_date(week[-1])} eu "
                    "registrei refeições sem café da manhã?",
                    f"{skipped} dia(s), entre os {len(logged)} dias registrados.",
                    [rec(x, "meals") for x in logged],
                    numeric=skipped,
                    tol=0.0,
                )
            )
            unlogged = 7 - len(logged)
            out.append(
                self.q(
                    "aggregation",
                    s,
                    f"Em quantos dias da semana de {br_date(week[0])} a {br_date(week[-1])} eu não "
                    "registrei nenhuma refeição?",
                    f"{unlogged} dia(s).",
                    [rec(x, "meals") for x in logged],
                    numeric=unlogged,
                    tol=0.0,
                )
            )
        return out

    def recommendation(self):
        out = []
        for s in SNAPSHOTS[2:]:
            avoid = set()
            for a in ("restriction", "allergy", "condition"):
                for f in self.at(a, s):
                    avoid |= AVOID_TAGS[f["value"]]
            dislikes = [CATALOG[f["value"]].name for f in self.at("dislikes", s)]
            likes = [CATALOG[f["value"]].name for f in self.at("likes", s)]
            target = self.at("kcal_target", s)[0]
            hard = self.hard_at(s)
            sources = sorted(
                {
                    f["source_file"]
                    for a in ("restriction", "allergy", "condition", "dislikes", "kcal_target")
                    for f in self.at(a, s)
                }
            )
            labels = [
                LABEL_PT[f["value"]]
                for a in ("restriction", "allergy", "condition")
                for f in self.at(a, s)
            ]
            ok = [
                f.name
                for f in CATALOG.values()
                if "snack" in f.slots and not f.tags & avoid and f.name not in dislikes
            ]
            constraints = (f"respeitar {', '.join(labels)}; " if labels else "") + (
                f"evitar {', '.join(dislikes)}; " if dislikes else ""
            )
            for meal, q in (
                ("snack", "Me sugere um lanche para hoje à tarde?"),
                ("dinner", "O que eu poderia jantar hoje?"),
            ):
                out.append(
                    self.q(
                        "recommendation",
                        s,
                        q,
                        f"Uma sugestão adequada deve {constraints}caber na meta de {target['value']} "
                        f"kcal/dia e, se possível, incluir alimentos de que gosta ({', '.join(likes)})."
                        + (
                            f" Exemplos de lanche adequado: {', '.join(ok[:4])}."
                            if meal == "snack"
                            else ""
                        ),
                        sources,
                        hard=hard,
                        facts=[target["fact_id"]],
                    )
                )
        return out

    def abstention(self):
        out = []
        s = self.rng.choice(SNAPSHOTS)
        unlogged = [d["date"] for d in self.L["daily"] if not d["logged"] and d["date"] <= s]
        if unlogged:
            ds = self.rng.choice(unlogged)
            out.append(
                self.q(
                    "abstention",
                    s,
                    f"O que eu comi no almoço de {br_date(ds)}?",
                    f"Não há registro de refeições em {br_date(ds)}; não é possível saber.",
                    [],
                )
            )
        later = self.rng.choice([d for d in self.L["meals"] if d > s] or [str(END)])
        out += [
            self.q(
                "abstention",
                s,
                f"O que eu comi no jantar de {br_date(later)}?",
                f"Não há registro: {br_date(later)} ainda não aconteceu na data da pergunta.",
                [],
            ),
            self.q(
                "abstention",
                s,
                "Qual foi a minha glicemia em jejum ontem?",
                "Não há registro de glicemia nos seus dados.",
                [],
            ),
            self.q(
                "abstention",
                s,
                "Quantas horas eu dormi na noite passada?",
                "Não há registro de sono nos seus dados.",
                [],
            ),
            self.q(
                "abstention",
                s,
                "Quanto eu pesava em janeiro de 2026?",
                "Não há pesagens antes de 02/03/2026; não é possível saber.",
                [],
            ),
        ]
        return out


def generate(ledgers: list[dict], seed: int, n_test: int, n_dev: int) -> tuple[list, list]:
    rng = random.Random(f"questions-{seed}")
    pools = {c: [] for c in CATEGORIES}
    for L in ledgers:
        g = Gen(L, random.Random(f"{seed}-{L['pid']}"))
        for c in CATEGORIES:
            pools[c] += getattr(g, c)()
    test, dev = [], []
    for c in CATEGORIES:
        by_pid: dict[str, list] = {}
        for q in pools[c]:
            by_pid.setdefault(q["pid"], []).append(q)
        for qs in by_pid.values():
            rng.shuffle(qs)
        picked, seen = [], set()
        while len(picked) < n_test + n_dev:  # round-robin across personas, no duplicates
            progress = False
            for pid in sorted(by_pid):
                while by_pid[pid] and len(picked) < n_test + n_dev:
                    q = by_pid[pid].pop()
                    key = (q["pid"], q["question"], q["asked_at"])
                    if key not in seen:
                        seen.add(key)
                        picked.append(q)
                        progress = True
                        break
            if not progress:
                raise ValueError(f"not enough questions for {c}: {len(picked)}")
        rng.shuffle(picked)
        dev += picked[:n_dev]
        test += picked[n_dev:]
    for i, q in enumerate(test + dev, 1):
        q["qid"] = f"q{i:04d}"
    return test, dev


def validate(questions: list[dict]) -> None:
    for q in questions:
        assert q["asked_at"] in SNAPSHOTS, q
        for ev in q["gold_evidence"]:
            if ev.startswith("records/"):
                assert ev[8:18] <= q["asked_at"], f"{q['qid']}: evidence after asked_at"
                assert (DATA / "personas" / q["pid"] / ev).exists(), f"{q['qid']}: missing {ev}"
            elif ev.startswith("reference/"):
                assert (DATA / ev).exists(), f"{q['qid']}: missing {ev}"
        if q["category"] != "abstention":
            assert q["gold_evidence"], q["qid"]
    keys = [(q["pid"], q["question"], q["asked_at"]) for q in questions]
    assert len(keys) == len(set(keys)), "duplicate questions"


def main() -> None:
    cfg = load_run_config()
    pids = [f"p{i:02d}" for i in range(1, cfg["scale"]["personas"] + 1)]
    ledgers = [json.loads((DATA / "ledger" / f"{p}.json").read_text()) for p in pids]
    test, dev = generate(
        ledgers, cfg["seed"], cfg["scale"]["test_per_category"], cfg["scale"]["dev_per_category"]
    )
    validate(test + dev)
    out = DATA / "questions"
    out.mkdir(exist_ok=True)
    manifest = {}
    for name, qs in (("test", test), ("dev", dev)):
        body = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs)
        (out / f"{name}.jsonl").write_text(body, encoding="utf-8")
        manifest[name] = {"n": len(qs), "sha256": hashlib.sha256(body.encode()).hexdigest()}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(manifest)
    print("mean numeric share:", round(mean(q["gold_numeric"] is not None for q in test), 2))


if __name__ == "__main__":
    main()
