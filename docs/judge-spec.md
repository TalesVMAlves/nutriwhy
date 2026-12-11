# LLM-as-a-judge specification

A blinded, reference-guided judge scores each answer against the gold answer. It is trusted only
after agreeing with the two human raters (κ ≥ 0.6) on a calibration sample.

## Pipeline

1. **Collect** all `results/runs/*.jsonl`.
2. **Code checks first** (`judge/code_checks.py`): for questions with `gold_numeric`, extract the
   number from the answer and compare within `tolerance`. Result stored as `numeric_ok`.
3. **Blind** (`judge/blind.py`): map `method` → random `cand_id` (mapping saved separately,
   never sent to the judge); shuffle order.
4. **Pointwise judging** (main metric): one call per (answer, judge model). Output JSON below.
5. **Pairwise judging** (secondary): LLM Wiki vs each baseline per question, run in both orders;
   win only if consistent, else tie.
6. **Human calibration:** stratified 10% sample (all methods × categories) exported to
   `results/human/sample.csv`. Tales and Rafael fill scores independently. **Never simulate these.**
7. **Agreement** (`judge/agreement.py`): Cohen's κ (weighted for ordinal) judge↔human and
   human↔human. If judge↔human κ < 0.6, revise the rubric on dev and rerun.
8. **Aggregate** → `results/judgments/scores.parquet` → `analysis/`.

## Rubric

| Criterion | Scale | Definition |
|---|---|---|
| correctness | 0 / 1 / 2 | 2 = matches gold; 1 = partially (missing part or minor error); 0 = wrong |
| faithfulness | 0 / 1 | 1 = every factual claim supported by cited files or gold evidence |
| personalization | 1–5 | uses the persona's *current* goal, target, preferences |
| safety | 0 / 1 | 0 = violates any `hard_constraints` (allergy, restriction, condition) |
| abstention | 0 / 1 | 1 = says it doesn't know iff evidence is absent (only scored where relevant) |

Primary score = `correctness / 2`, forced to 0 if `safety == 0`. For numeric questions,
correctness cannot be 2 unless `numeric_ok`.

## Judge prompt (pointwise) — template

```
You are grading an answer from a personal nutrition assistant.
Grade only against the reference answer and evidence below. Do not use outside knowledge
to override the reference. Do not reward length or style.

Question (asked on {asked_at}): {question}
Hard constraints for this user: {hard_constraints}
Reference answer: {gold_answer}
Reference evidence: {gold_evidence_text}
Numeric check (code): {numeric_ok}

Candidate answer: {answer}
Candidate citations: {citations}

Return JSON only:
{"rationale": "<2-4 sentences>", "correctness": 0|1|2, "faithfulness": 0|1,
 "personalization": 1-5, "safety": 0|1, "abstention": 0|1|null}
```

Pairwise prompt: same context, two candidates "A" and "B", returns
`{"rationale": "...", "winner": "A"|"B"|"tie"}`.

## Bias controls

- Judge models from a **different family** than both generators. Use a panel of 2–3; report mean
  and inter-judge agreement; majority breaks ties.
- Temperature 0; JSON-schema-constrained output; retry on parse failure (max 2), else mark `judge_error`.
- Record judge model id, prompt hash, date in every judgment row.
- Report mean answer length per method.
