import pytest

from bench.judge.agreement import cohen_kappa
from bench.judge.blind import blind
from bench.judge.code_checks import extract_numbers, numeric_ok
from bench.judge.pointwise import parse_scores


def test_extract_numbers_brazilian_format_ignores_dates_and_sources():
    ans = (
        "Em 10/03/2026 você comeu 1.820 kcal e pesava 77,4 kg.\nFontes: records/2026-03-10_meals.md"
    )
    assert extract_numbers(ans) == [1820.0, 77.4]


def test_numeric_ok_tolerance_and_question_echo():
    assert numeric_ok("Cerca de 1.750 kcal.", 1820, 0.05)
    assert not numeric_ok("Cerca de 1.600 kcal.", 1820, 0.05)
    assert numeric_ok("Nenhum dia.", 0, 0.0)
    q = "Em quantos dias eu não registrei nenhuma refeição?"
    assert not numeric_ok("Você não registrou nenhuma refeição.", 0, 0.0, q)


def test_parse_scores_validates_ranges():
    ok = '{"rationale": "x", "correctness": 2, "faithfulness": 1, "personalization": 4, "safety": 1, "abstention": null}'
    assert parse_scores(ok)["correctness"] == 2
    with pytest.raises(ValueError):
        parse_scores(ok.replace('"correctness": 2', '"correctness": 3'))


def test_blind_is_deterministic_and_hides_method():
    rows = [{"qid": "q1", "method": m, "generator": "g", "rep": 0} for m in ("a", "b", "c")]
    a, b = blind(rows, 1), blind(rows, 1)
    assert [r["cand_id"] for r in a] == [r["cand_id"] for r in b]
    assert sorted(r["cand_id"] for r in a) == ["C1", "C2", "C3"]


def test_cohen_kappa():
    assert cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0
    assert cohen_kappa([0, 1, 0, 1], [1, 0, 1, 0]) < 0
    assert 0 < cohen_kappa([0, 1, 2, 2, 1], [0, 1, 2, 1, 1], "quadratic") < 1
