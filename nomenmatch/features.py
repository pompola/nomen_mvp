"""Признаки запроса (п. 5.4 ТЗ): компонентный разбор + маскированный текст для TF-IDF."""
from __future__ import annotations
import re
from .components import DIMS_RE, Components
from .textnorm import normalize


def masked_text(s: str) -> str:
    """Запрос без чисел размеров/класса/группы: по тексту сравниваются формулировки, а не размеры."""
    t = normalize(s).lower()
    t = DIMS_RE.sub(" dxt ", t)
    t = re.sub(r"(?<![а-яa-z0-9])[кk]\s?-?\d{2,3}(?!\d)", " klass ", t)
    t = re.sub(r"групп[аы]?\s*\d", " grp ", t)
    t = re.sub(r"№\s*\d", " num ", t)
    t = re.sub(r"\b\d{1,3}(?:[.,]\d+)?\s*(?=мм|м\b|%|дж)", " n ", t)
    return t


def feature_doc(s: str, c: Components) -> str:
    """Документ для TF-IDF: маскированный текст + категориальные признаки компонентов как «слова»."""
    extra = [f"kind_{c.kind}", f"sub_{c.subkind}" if c.subkind else "",
             "weld" if c.weld else "", "in_coat" if c.inner_coating else "", "out_coat" if c.outer_coating else "",
             "ppu" if c.ppu else "", "paint" if c.paint else "", "impact" if c.impact else "",
             "equiv" if c.equiv else "", "quest" if c.questionnaire else "", "api" if c.api else "",
             f"letter_{c.letter}" if c.letter else "", f"conn_{c.connection}" if c.connection else "",
             "has_group" if c.group is not None else "no_group", "has_class" if c.klass else "no_class"]
    return masked_text(s) + " " + " ".join(x for x in extra if x)
