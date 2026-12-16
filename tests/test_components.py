from nomenmatch.components import parse
from nomenmatch.textnorm import normalize, num, fmt_num


def test_normalize_latin_x_and_ttt():
    assert "219х10" in normalize("Труба 219x10 К42 ТТТ -01.02 .04-01")
    assert "ТТТ-01.02.04-01" in normalize("Труба 219x10 К42 ТТТ -01.02 .04-01")


def test_numbers():
    assert num("8,94") == 8.94 and fmt_num(8.5) == "8,5" and fmt_num(8.0) == "8"


def test_pipe_request():
    c = parse("Труба электросварная группа 3 219х10 К42 ТТТ-01.02.04-01")
    assert (c.kind, c.D, c.t, c.klass, c.group) == ("электросварная", 219.0, 10.0, "К42", 3)


def test_bare_group_and_class_group():
    assert parse("Труба электросварная 2 426х10 К52 ТУ 24.20.13-021-12281990-2020").group == 2
    assert parse("Труба бесшовная 89х8-К52-4 ТУ 24.20.13.110-128-00186654-2019").group == 4


def test_casing_and_tubing():
    c = parse("Труба обсадная электросварная ОТТМ-245х8,94-Дс ТУ 14-3Р-30-2015 или эквивалент")
    assert (c.kind, c.D, c.t, c.letter, c.equiv) == ("обсадная", 245.0, 8.94, "Д", True)
    assert parse("Труба НКТ 73х5,5-К ГОСТ 633-80 А").kind == "НКТ"


def test_kind_by_standard():
    assert parse("Труба 273х8 ГОСТ 8732-78 В-09Г2С ГОСТ 8731-74").kind == "бесшовная"


def test_drill_pipes_out_of_scope():
    c = parse("Труба ведущая бурильная ВБТ 89х89 мм, 4145H")
    assert c.kind == "другое" and not c.has_dims


def test_standards_without_year():
    c = parse("Труба бесшовная 159х6 09Г2С-В ГОСТ 8732-78, ГОСТ 8731-74")
    assert c.standards == frozenset({"гост 8732", "гост 8731"})
