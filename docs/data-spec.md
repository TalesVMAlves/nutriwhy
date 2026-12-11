# Data specification

All dates are ISO `YYYY-MM-DD`. Simulated period: choose one 8–12 week window
(e.g., 2026-03-02 to 2026-05-24) shared by all personas. Language of records: Portuguese.

## Reference corpus — `data/reference/`

| File | Source | Notes |
|---|---|---|
| `taco/<food_group>.md` + `taco/taco.csv` | TACO (NEPA/Unicamp), PDF provided by user | per 100 g: kcal, protein, lipids, carbs, fiber, main micros |
| `guia/<NN>_<chapter>.md` | Guia Alimentar para a População Brasileira | one file per chapter |
| `formulas/energy.md` | Mifflin-St Jeor + activity factors | short, with worked example |
| `conditions/*.md` | optional | each with cited source |

Every reference file starts with frontmatter: `source`, `title`, `url` (if any).

## Personas — `data/personas/<pid>/`

`pid` = `p01`…`p20`.

`profile.md` — static baseline at the start of the window (what Closed-book sees):

```yaml
---
pid: p03
name: "Ana"            # fictional
age: 34
sex: F
height_cm: 165
weight_kg_start: 78.0
activity: moderate     # sedentary | light | moderate | active | very_active
goal_start: lose       # lose | maintain | gain
kcal_target_start: 1700
restrictions: [lactose_intolerance]
conditions: []
preferences: {likes: [feijão, frango], dislikes: [quiabo]}
---
Free-text description of routine and context.
```

`records/YYYY-MM-DD_<kind>.md`, `kind` ∈ `meals | weighin | consult | chat`:

- `meals`: list of meals with time, foods, portions in household or grams (sometimes vague on purpose).
- `weighin`: weight, optional waist.
- `consult`: notes from a fictional nutritionist; where goal/target/restriction changes are announced.
- `chat`: short user messages ("hoje comi fora", "descobri que tenho alergia a amendoim").

Each record has frontmatter `pid`, `date`, `kind`. Noise: ~5% missing days, occasional typos,
1–2 corrected entries ("correção: no almoço de ontem foram 2 colheres de arroz, não 4").

## Planted events (per persona, 3–5 each, varied)

`goal_change`, `new_allergy`, `new_condition`, `plateau`, `target_change`, `preference_flip`,
`corrected_entry`, `travel_week` (irregular logs). Each event is introduced in a specific
record file and logged in the ledger.

## Ledger — `data/ledger/<pid>.json` (hidden from all methods)

```json
{
  "pid": "p03",
  "facts": [
    {"fact_id": "p03-f012", "attribute": "allergy", "value": "amendoim",
     "valid_from": "2026-04-13", "valid_to": null,
     "source_file": "records/2026-04-13_chat.md", "event": "new_allergy"},
    {"fact_id": "p03-f004", "attribute": "kcal_target", "value": 1700,
     "valid_from": "2026-03-02", "valid_to": "2026-04-06",
     "source_file": "profile.md"}
  ],
  "daily": [
    {"date": "2026-03-02", "kcal": 1820, "protein_g": 92, "meals_logged": 4,
     "skipped_breakfast": false, "weight_kg": null}
  ]
}
```

`daily` is computed by code from meal records + TACO, not by an LLM.
Generation order: ledger (events + plan) first → records rendered from the ledger by an LLM →
code re-parses records and checks they match the ledger (fail loudly on mismatch).

## Questions — `data/questions/{dev,test}.jsonl`

```json
{"qid": "q0142", "pid": "p03", "category": "knowledge_update",
 "asked_at": "2026-04-20",
 "question": "Posso comer paçoca no lanche?",
 "gold_answer": "Não. Desde 13/04 você relatou alergia a amendoim; paçoca contém amendoim.",
 "gold_numeric": null, "tolerance": null,
 "gold_evidence": ["records/2026-04-13_chat.md", "reference/taco/leguminosas.md"],
 "hard_constraints": ["no_peanut"],
 "fact_ids": ["p03-f012"]}
```

Categories: `single_fact_personal`, `single_fact_reference`, `multi_hop`, `knowledge_update`,
`temporal`, `aggregation`, `recommendation`, `abstention`. Roughly balanced; at least 30 per category
in test. `asked_at` must be ≥ the date of every gold evidence file (except abstention).
Numeric questions set `gold_numeric` and `tolerance` (e.g., 0.05 relative for kcal).

## Method outputs — `results/runs/<run_id>.jsonl`

```json
{"run_id": "2026-10-20_gpt_rag-hybrid", "qid": "q0142", "method": "rag_hybrid",
 "generator": "<model id>", "rep": 0, "answer": "...", "citations": ["records/2026-04-13_chat.md"],
 "usage": {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "latency_s": 0.0,
           "tool_calls": 0, "tokens_read": 0},
 "files_seen": ["..."], "error": null, "git_commit": "abc123", "config_hash": "..."}
```

Ingest/lint usage goes to `results/ingest/<method>_<pid>.jsonl` with the same `usage` shape.
