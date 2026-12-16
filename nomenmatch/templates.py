"""Шаблоны замены («скелеты»): текст замены с плейсхолдерами {D} {t} {K} {g} {S} (п. 4.5, шаг 5)."""
from __future__ import annotations
import re
from .components import DIMS_RE, Components, parse
from .textnorm import normalize, num, fmt_num
from .variants import split_variants


def _variant_skeleton(v: str, tc: Components) -> str:
    s = normalize(v)

    def dims_sub(m):
        if tc.D is not None and num(m.group(1)) == tc.D and num(m.group(2)) == tc.t:
            return "{D}х{t}"
        return m.group(0)
    s = DIMS_RE.sub(dims_sub, s)
    if tc.klass:
        digits = tc.klass[1:]
        s = re.sub(rf"(?<![А-Яа-яA-Za-z0-9])[КK]\s?-?{digits}(?!\d)", "{K}", s)
    if tc.group is not None:
        g = tc.group
        s = re.sub(rf"(?<![А-Яа-яA-Za-z])И{g}-", "И{g}-", s)
        s = re.sub(rf"(\{{K\}}-){g}(?=[\s\-,;]|$)", r"\1{g}", s)
    if tc.letter:
        L = tc.letter
        s = re.sub(rf"(\}}\s?-?|(?<=\d)-){L}с?\d?(?=[\s\-,;]|$)", lambda m: (m.group(1) if m.group(1).startswith("}") else "-") + "{S}", s) \
            if False else s
        # буква после размеров: «…х{t}-Д» ; буква до размеров: «Е-{D}х{t}»
        s = re.sub(rf"(\{{t\}}\s?-){L}с?\d?(?=[\s\-,;]|$)", r"\1{S}", s)
        s = re.sub(rf"(?<=[-\s]){L}с?\d?(?=-\{{D\}})", "{S}", s)
    return s


def make_template(tgt_cell: str, tc: Components | None = None) -> str:
    vs = split_variants(tgt_cell)
    if tc is None:
        tc = parse(vs[0], target=True)
    return " или ".join(_variant_skeleton(v, tc) for v in vs)


def fill_template(tpl: str, D, t, klass, group, letter, sep=",") -> tuple[str, list[str]]:
    """Подставляет параметры запроса; возвращает (текст, список ненайденных плейсхолдеров)."""
    missing = []

    def val(name, v, f=lambda x: str(x)):
        if "{" + name + "}" in tpl and v is None:
            missing.append(name)
        return f(v) if v is not None else "?"
    out = tpl
    out = out.replace("{D}", val("D", D, lambda x: fmt_num(x, sep)))
    out = out.replace("{t}", val("t", t, lambda x: fmt_num(x, sep)))
    out = out.replace("{K}", val("K", klass))
    out = out.replace("{g}", val("g", group))
    out = out.replace("{S}", val("S", letter))
    return out, missing
