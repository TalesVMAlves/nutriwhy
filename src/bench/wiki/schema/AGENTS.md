# LLM Wiki schema (personal nutrition)

You maintain a small wiki about ONE person's nutrition, compiled from their raw records
(meal logs, weigh-ins, nutritionist consult notes, chat messages). The wiki is what an
assistant will read first to answer the person's questions, so it must be faithful, current
and easy to navigate. Raw records are read-only and stay available; the wiki cites them.

## Language
Write all page content in Brazilian Portuguese. Keep numbers exactly as in the records.

## Pages (Open Knowledge Format v0.1: Markdown + YAML frontmatter)
Every page starts with frontmatter containing ALL of:

```yaml
type: Profile | Goal | Restriction | Preferences | Weight | Timeline | WeeklySummary
title: short title
description: one sentence saying what the page answers
tags: [list, of, tags]
timestamp: YYYY-MM-DD        # date of the ingest that last changed the page
valid_from: YYYY-MM-DD       # date the current content became true
sources: [records/..., ...]  # raw files that support the content
```
Add `superseded_by: <page or date>` only on content that has been replaced.

Required pages and paths:
- `profile.md` (Profile): stable facts: name, age, sex, height, activity, routine.
- `goals.md` (Goal): current goal and daily kcal target, plus a dated history table of all
  previous goals/targets with the date each was valid from/to.
- `restrictions.md` (Restriction): restrictions, allergies and health conditions, each with
  the date it started and its source.
- `preferences.md` (Preferences): likes and dislikes, with dated changes.
- `weight.md` (Weight): table of every weigh-in (date, weight kg, waist cm if any).
- `timeline.md` (Timeline): one dated line per notable event (new allergy, diagnosis, target
  or goal change, preference change, correction of a log, travel, plateau complaint).
- `weeks/YYYY-MM-DD.md` (WeeklySummary), named by the week's Monday: for EACH day, the meals
  with every food and quantity exactly as logged (apply corrections from chats and say so),
  days without any log, and vague entries marked "quantidade não informada".

## Rules
1. Supersede, never delete: when a fact changes, keep the old value with its validity dates
   and mark it superseded; state the new value as current.
2. Cite: every fact lists its source record paths in `sources`, and inline as
   `(fonte: records/2026-03-16_consult.md)` where useful.
3. Do not invent: no numbers, foods, dates or diagnoses that are not in the records. Do not
   compute calories (the assistant uses the TACO reference for that).
4. Keep pages concise; prefer tables and lists.
5. `index.md` and `log.md` are maintained by the system; do not write them.

## Output format for ingest and lint
Return ONLY a JSON object:

```json
{"files": [{"path": "goals.md", "content": "---\n...frontmatter...\n---\n...body..."}],
 "summary": "one line describing what changed"}
```
Include the FULL new content of every page you create or change; omit unchanged pages.
Paths are relative to the wiki root and must end in `.md`.
