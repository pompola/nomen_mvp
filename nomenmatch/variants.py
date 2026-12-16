"""Разбор ячейки «Замены» на варианты (FR-03)."""
from __future__ import annotations
import re


def clean_text(t: str) -> str:
    t = str(t).replace("\r", "")
    t = re.sub(r"[ \t\u00a0]+", " ", t)
    return t.strip()


def split_variants(cell: str) -> list[str]:
    """Варианты разделены словом «или», переносом строки перед «Труба…» либо склеены без пробела
    («…2020Труба электросварная…»). Первый вариант считается основным."""
    t = clean_text(cell)
    t = re.sub(r"(?<=\S)(?=Труб[аы]\s)", " или ", t)          # склейка «…2020Труба …»
    t = re.sub(r"\n(?=\s*Труб)", " или ", t)                   # перенос строки между вариантами
    t = re.sub(r"\s*\n\s*", " ", t)                            # прочие переносы — внутри варианта
    parts = re.split(r"\s+или\s+", t)
    out = []
    for p in parts:
        p = re.sub(r"(?:,\s*){2,}", ", ", p)                    # «, , »
        p = re.sub(r"[\s,;]+$", "", p).strip()
        if p:
            out.append(p)
    return out or [t]


def first_variant(cell: str) -> str:
    return split_variants(cell)[0]
