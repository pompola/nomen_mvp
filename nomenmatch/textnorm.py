"""Нормализация текста (FR-02)."""
from __future__ import annotations
import re
import unicodedata

_LAT2CYR = str.maketrans({"K": "К", "P": "Р", "E": "Е", "A": "А", "B": "В", "C": "С",
                          "H": "Н", "M": "М", "T": "Т", "O": "О", "X": "Х", "x": "х",
                          "k": "к", "p": "р", "e": "е", "a": "а", "c": "с", "o": "о"})


def norm_key(s: str) -> str:
    """Ключ для дедупликации/сопоставления: нижний регистр, пробелы схлопнуты."""
    return re.sub(r"\s+", " ", str(s).replace("\n", " ")).strip().lower()


def normalize(s: str) -> str:
    """Приводит запрос к единому виду, не теряя смысла.

    * NBSP/пробелы схлопываются;
    * «x», «X», «×», латинская/кириллическая «х» между числами -> «х»;
    * склеенные/разорванные ссылки на ТТТ-01.02.04-01 восстанавливаются;
    * десятичная запятая сохраняется (число разбирается отдельно функцией num()).
    """
    s = str(s).replace("№", "\ue000")            # NFKC превращает «№» в «No» — сохраняем знак номера
    s = unicodedata.normalize("NFKC", s).replace("\ue000", "№")
    s = s.replace("\u00a0", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(?<=\d)\s*[xXхХ×*]\s*(?=\d)", "х", s)
    # ТТТ -01.02 .04-01 / ТТ Т-01.02-08
    s = re.sub(r"Т\s?Т\s?Т\s*-\s*01\s*\.\s*02\s*\.?\s*(\d{2})?\s*-?\s*(\d{2})",
               lambda m: "ТТТ-01.02" + (f".{m.group(1)}" if m.group(1) else "") + f"-{m.group(2)}", s)
    # частые разрывы слов
    for bad, good in [("покрыт ием", "покрытием"), ("п окрытием", "покрытием"), ("покры тием", "покрытием"),
                      ("тип а", "типа"), ("град.С", "град.С")]:
        s = s.replace(bad, good)
    return s


def latin_to_cyr_token(tok: str) -> str:
    return tok.translate(_LAT2CYR)


def num(s: str | None) -> float | None:
    """'8,94' / '8.94' -> 8.94."""
    if s is None:
        return None
    try:
        return float(str(s).replace(",", ".").strip())
    except ValueError:
        return None


def fmt_num(v: float | None, sep: str = ",") -> str:
    """Форматирует число без хвостовых нулей: 8.0 -> '8', 8.5 -> '8,5'."""
    if v is None:
        return "?"
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    txt = f"{v:.3f}".rstrip("0").rstrip(".")
    return txt.replace(".", sep)
