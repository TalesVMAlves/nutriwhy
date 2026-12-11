"""Blinding: map (method, generator, rep) -> random candidate id per question."""

from __future__ import annotations

import json
import random
from pathlib import Path


def blind(rows: list[dict], seed: int, map_path: Path | None = None) -> list[dict]:
    """Return rows with a 'cand_id' (e.g. 'C3'), shuffled within each question."""
    by_q: dict[str, list[dict]] = {}
    for r in rows:
        by_q.setdefault(r["qid"], []).append(r)
    out, mapping = [], {}
    for qid in sorted(by_q):
        cands = sorted(by_q[qid], key=lambda r: (r["method"], r["generator"], r["rep"]))
        random.Random(f"{seed}-{qid}").shuffle(cands)
        for i, r in enumerate(cands, 1):
            cid = f"C{i}"
            mapping[f"{qid}/{cid}"] = {k: r[k] for k in ("method", "generator", "rep")}
            out.append({**r, "cand_id": cid})
    if map_path:
        map_path.parent.mkdir(parents=True, exist_ok=True)
        map_path.write_text(json.dumps(mapping, indent=1))
    return out
