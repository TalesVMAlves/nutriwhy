"""Re-parse rendered records and check them against the ledger. Fails loudly on mismatch."""

from __future__ import annotations

import difflib
import re
from pathlib import Path

from bench.datagen.records import SLOT_PT, correction_text
from bench.nutrition import CATALOG

_UNITS = sorted(
    {u for f in CATALOG.values() for u in (f.unit, f.unit_plural)}, key=len, reverse=True
)
ITEM = re.compile(rf"^- (\d+) ({'|'.join(map(re.escape, _UNITS))}) de (.+)$")
VAGUE = re.compile(r"^- um pouco de (.+)$")
SLOT_BY_PT = {v: k for k, v in SLOT_PT.items()}
NAMES = {f.name: f.key for f in CATALOG.values()}


class ValidationError(AssertionError):
    pass


def match_food(written: str) -> str:
    hit = difflib.get_close_matches(written, list(NAMES), n=1, cutoff=0.75)
    if not hit:
        raise ValidationError(f"unknown food {written!r}")
    return NAMES[hit[0]]


def parse_meals(text: str) -> list[dict]:
    meals, cur = [], None
    for line in text.splitlines():
        if line.startswith("## "):
            title = re.sub(r"\s*\(\d\d:\d\d\)$", "", line[3:]).strip()
            cur = {"slot": SLOT_BY_PT[title], "items": []}
            meals.append(cur)
        elif m := VAGUE.match(line):
            cur["items"].append({"food": match_food(m.group(1)), "qty": None})
        elif m := ITEM.match(line):
            cur["items"].append({"food": match_food(m.group(3)), "qty": int(m.group(1))})
    return meals


def validate_persona(pdir: Path, ledger: dict) -> dict:
    """Check every meals record, weigh-in and correction; return a size report."""
    corrections = {
        f["value"]["meal_date"]: f["value"]
        for f in ledger["facts"]
        if f["attribute"] == "correction"
    }
    daily = {d["date"]: d for d in ledger["daily"]}
    for ds, planned in ledger["meals"].items():
        parsed = parse_meals((pdir / "records" / f"{ds}_meals.md").read_text(encoding="utf-8"))
        if [m["slot"] for m in parsed] != [m["slot"] for m in planned]:
            raise ValidationError(f"{ds}: slots differ")
        total = 0.0
        for pm, lm in zip(parsed, planned, strict=True):
            for pi, li in zip(pm["items"], lm["items"], strict=True):
                if pi["food"] != li["food"]:
                    raise ValidationError(f"{ds}: food {pi['food']} != {li['food']}")
                qty = pi["qty"]
                fix = corrections.get(ds)
                if fix and fix["food"] == li["food"] and fix["meal"] == lm["slot"]:
                    chat = (pdir / "records" / f"{fix_date(ledger, ds)}_chat.md").read_text()
                    if correction_text(fix) not in chat or qty != fix["wrong"]:
                        raise ValidationError(f"{ds}: correction not rendered as planned")
                    qty = fix["right"]
                if qty is None:  # vague entry: quantity unknowable from the record
                    if not li.get("vague"):
                        raise ValidationError(f"{ds}: unexpected vague item")
                    qty = li["qty"]
                elif qty != li["qty"]:
                    raise ValidationError(f"{ds}: qty {qty} != {li['qty']} for {li['food']}")
                total += CATALOG[li["food"]].kcal(qty)
        if round(total) != daily[ds]["kcal"]:
            raise ValidationError(f"{ds}: kcal {round(total)} != ledger {daily[ds]['kcal']}")
    for d in ledger["daily"]:
        if d["weight_kg"] is not None:
            text = (pdir / "records" / f"{d['date']}_weighin.md").read_text()
            if f"{d['weight_kg']:.1f}".replace(".", ",") not in text:
                raise ValidationError(f"{d['date']}: weigh-in mismatch")
    files = sorted(pdir.rglob("*.md"))
    chars = sum(len(f.read_text(encoding="utf-8")) for f in files)
    return {"pid": ledger["pid"], "files": len(files), "chars": chars, "tokens_est": chars // 4}


def fix_date(ledger: dict, meal_date: str) -> str:
    return next(
        f["valid_from"]
        for f in ledger["facts"]
        if f["attribute"] == "correction" and f["value"]["meal_date"] == meal_date
    )
