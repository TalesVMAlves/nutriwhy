"""Generate personas, ledgers and records, then validate."""

from __future__ import annotations

import argparse
import json
import shutil

from bench.config import ROOT, load_run_config
from bench.datagen import personas as P
from bench.datagen.ledger import build_ledger
from bench.datagen.records import mock_text, render_all
from bench.datagen.validate import validate_persona
from bench.llm import LLM

DATA = ROOT / "data"


def main(argv=None) -> list[dict]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_run_config()
    n = cfg["scale"]["personas"]
    llm = LLM("datagen_1", mock=args.mock, mock_responder=mock_text, run_cfg=cfg)
    reports = []
    for persona in P.PERSONAS[:n]:
        pdir = DATA / "personas" / persona["pid"]
        if pdir.exists():
            shutil.rmtree(pdir)
        ledger = build_ledger(persona, cfg["seed"])
        (DATA / "ledger").mkdir(exist_ok=True)
        (DATA / "ledger" / f"{persona['pid']}.json").write_text(
            json.dumps(ledger, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        P.write_profile(persona, pdir)
        render_all(persona, ledger, pdir, llm, cfg["seed"], cfg["concurrency"]["api"])
        reports.append(validate_persona(pdir, ledger))
        print(reports[-1])
    total = sum(r["tokens_est"] for r in reports)
    print(f"total ≈ {total:,} tokens across {len(reports)} personas")
    return reports


if __name__ == "__main__":
    main()
