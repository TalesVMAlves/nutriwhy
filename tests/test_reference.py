import csv

import pytest

from bench.config import ROOT
from bench.reference.guia import fix_garbled
from bench.reference.taco import MAIN_ROW, parse_value

REF = ROOT / "data" / "reference"


def test_parse_value_handles_trace_na_and_footnotes():
    assert parse_value("69,1") == 69.1
    assert parse_value("Tr") == 0.0
    assert parse_value("NA") is None and parse_value("*") is None
    assert parse_value("20a") == 20.0


def test_main_row_regex_rejects_mineral_rows():
    food = "   3    Arroz, tipo 1, cozido    69,1  128  537  2,5  0,2  NA  28,1  1,6  0,1  4  2"
    mineral = "   21          Tr        91       0,5    272        69       Tr      0,6          NA"
    assert MAIN_ROW.match(food).group(2) == "Arroz, tipo 1, cozido"
    assert MAIN_ROW.match(mineral) is None


def test_fix_garbled_decodes_shifted_font():
    assert fix_garbled("DOLPHQWDUHV\x037RGRV") == "alimentares Todos"
    assert fix_garbled("6D~GH\x03UHFRPHQGDo}HV") == "Saúde recomendações"
    assert fix_garbled("Arroz feijão") == "Arroz feijão"


@pytest.mark.skipif(not (REF / "taco" / "taco.csv").exists(), reason="corpus not built")
def test_built_taco_spot_values():
    rows = {int(r["id"]): r for r in csv.DictReader((REF / "taco" / "taco.csv").open())}
    assert len(rows) == 597
    assert rows[3]["descricao"] == "Arroz, tipo 1, cozido" and float(rows[3]["kcal"]) == 128
    assert float(rows[261]["sodio_mg"]) == 579  # Manteiga, com sal
