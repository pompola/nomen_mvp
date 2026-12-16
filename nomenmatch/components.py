"""Разбор наименования МТР на компоненты (FR-04).

Один и тот же парсер применяется и к запросам клиента, и к заменам (п. 4.5 ТЗ).
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field, asdict
from .textnorm import normalize, num, latin_to_cyr_token

DIMS_RE = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)х(\d+(?:[.,]\d+)?)(?!\d)")
CLASS_RE = re.compile(r"(?<![А-Яа-яA-Za-z0-9])[КK]\s?-?(\d{2,3})(?![\d])")
GROUP_RE = re.compile(r"групп[аы]?\s*(\d)", re.I)
TGT_GROUP_RE = re.compile(r"(?<![А-Яа-яA-Za-z])И(\d)-")
BARE_GROUP_RE = re.compile(r"(?:бесшовная|электросварная)\s+(\d)\s+\d+(?:[.,]\d+)?х", re.I)   # «Труба электросварная 2 426х10»
CLASS_GROUP_RE = re.compile(r"(?<![А-Яа-яA-Za-z0-9])[КK]\d{2}-(\d)(?=[\s\-,;]|$)")            # «К52-4»
LETTER_RE = re.compile(r"(?:(?<=[-\s])|^)([ДЕЛКМР])(с?)(\d?)(?=[-\s,;]|$)")
GOST_RE = re.compile(r"ГОСТ\s*(Р\s*)?([\d][\d\.]*)(?:\s*-\s*(\d{2,4}))?", re.I)
TU_RE = re.compile(r"ТУ\s*([\d][\w\.\-/]*[\w])", re.I)
TTT_RE = re.compile(r"ТТТ-[\d\.\-]+", re.I)
CONN_RE = re.compile(r"(ОТТМ|ОТТГ|БАТТРЕСС|БАТРЕСС|BC|ВС)(?![А-Яа-я])", re.I)


@dataclass
class Components:
    raw: str = ""
    kind: str = "другое"          # бесшовная / электросварная / обсадная / НКТ / НКМ / другое
    subkind: str = ""             # для «другое»: бурильная, стальная, ...
    weld: bool = False            # обсадная электросварная
    D: float | None = None
    t: float | None = None
    klass: str | None = None      # К52
    group: int | None = None      # 1..4
    letter: str | None = None     # группа прочности ГОСТ 632/633 (Д, Е, Л, К, ...)
    connection: str | None = None
    inner_coating: bool = False
    outer_coating: bool = False
    ppu: bool = False
    paint: bool = False
    impact: bool = False          # ударная вязкость KCV/KCU
    equiv: bool = False           # «или эквивалент»
    questionnaire: bool = False   # опросный лист / ТЗ
    api: bool = False             # API/ГОСТ 31446 (R3, N80, К55 ...)
    standards: frozenset = field(default_factory=frozenset)
    ttt: str | None = None

    @property
    def has_dims(self) -> bool:
        return self.D is not None and self.t is not None

    @property
    def key(self):
        """Ключевые параметры из ТЗ: тип + D×t + класс прочности К."""
        return (self.kind, self.D, self.t, self.klass)

    def to_dict(self):
        d = asdict(self)
        d["standards"] = sorted(self.standards)
        return d


def norm_standard(kind: str, m) -> str:
    """Стандарт без года, нижний регистр: 'ГОСТ 8732-78' -> 'гост 8732'."""
    if kind == "гост":
        pr = "р " if m.group(1) else ""
        return f"гост {pr}{m.group(2).rstrip('.')}"
    body = m.group(1).lower()
    body = re.sub(r"-(?:19|20)\d{2}$", "", body)
    if re.search(r"-\d{2}$", body) and body.count("-") >= 3:
        body = re.sub(r"-\d{2}$", "", body)
    return f"ту {body}"


def parse_standards(s: str) -> frozenset:
    out = set()
    for m in GOST_RE.finditer(s):
        out.add(norm_standard("гост", m))
    for m in TU_RE.finditer(s):
        out.add(norm_standard("ту", m))
    return frozenset(out)


def detect_kind(low: str):
    if "обсадн" in low:
        return "обсадная", ""
    if re.search(r"\bнкт\b|насосно|нкт[-\s]?\d|нктв|нкто|нктн", low):
        return "НКТ", ""
    if re.search(r"\bнкм\b", low):
        return "НКМ", ""
    if "бурильн" in low or "убт" in low:
        return "другое", "бурильная"
    if "ведущ" in low:
        return "другое", "ведущая"
    if "бесшовн" in low:
        return "бесшовная", ""
    if "электросвар" in low or "э/с" in low:
        return "электросварная", ""
    if re.search(r"стальн", low):
        return "другое", "стальная"
    return "другое", ""


def parse(text: str, target: bool = False) -> Components:
    """Разбор строки. target=True — разбор замены (допускает форму «И4-57х6-К52»)."""
    c = Components(raw=str(text))
    s = normalize(text)
    low = s.lower()
    c.kind, c.subkind = detect_kind(low)
    c.weld = c.kind == "обсадная" and "электросвар" in low

    m = DIMS_RE.search(s)
    if m:
        c.D, c.t = num(m.group(1)), num(m.group(2))
    # класс прочности К52 (латинскую K приводим к кириллице)
    mk = CLASS_RE.search(s)
    if mk:
        c.klass = latin_to_cyr_token("K") + mk.group(1)
    c.api = bool(re.search(r"31446|api|psl|\bR[1-3]\b|\bN80\b", s, re.I))
    mg = GROUP_RE.search(s)
    if mg:
        c.group = int(mg.group(1))
    else:
        for rx in (TGT_GROUP_RE, BARE_GROUP_RE, CLASS_GROUP_RE):
            mt = rx.search(s)
            if mt:
                c.group = int(mt.group(1))
                break
    if c.kind in ("обсадная", "НКТ", "НКМ") and m:
        lo, hi = max(0, m.start() - 16), min(len(s), m.end() + 16)
        for ml in LETTER_RE.finditer(s[lo:hi]):
            c.letter = ml.group(1)
            break
    mc = CONN_RE.search(s)
    if mc:
        c.connection = latin_to_cyr_token(mc.group(1)).upper().replace("БАТРЕСС", "БАТТРЕСС")
    c.inner_coating = "внутренн" in low
    c.outer_coating = "наружн" in low or "усиленного типа" in low
    c.ppu = "ппу" in low
    c.paint = "лакокрас" in low
    c.impact = bool(re.search(r"kc[uv]|ударн", low))
    c.equiv = "или эквивалент" in low
    c.questionnaire = bool(re.search(r"опросн|техническое задание|\bтз\b|\bол\b", low))
    c.standards = parse_standards(s)
    # вид изделия по стандарту, если он не назван словом («Труба 273х8 ГОСТ 8732-78 …»)
    if c.kind == "другое" and not c.subkind:
        std = " ".join(c.standards)
        for pat, kind in ((r"гост 87(?:31|32|34)\b|гост 32528", "бесшовная"),
                          (r"гост 107(?:04|05|06)\b|гост 20295", "электросварная"),
                          (r"гост 632\b", "обсадная"), (r"гост 633\b", "НКТ")):
            if re.search(pat, std):
                c.kind = kind
                break
    if c.subkind in ("бурильная", "ведущая"):   # «89х89», «OD 121/ID 51х35» — не D×t трубы
        c.D = c.t = None
    mt = TTT_RE.search(s)
    c.ttt = mt.group(0).lower() if mt else None
    return c


def completeness(c: Components) -> float:
    """Доля обязательных компонентов, найденных в запросе (для уверенности)."""
    score = 0.0
    score += 0.4 if c.has_dims else 0.0
    score += 0.3 if c.kind != "другое" else 0.0
    if c.kind in ("бесшовная", "электросварная"):
        score += 0.15 if c.klass or c.standards else 0.0
        score += 0.15 if (c.group is not None or c.standards) else 0.0
    else:
        score += 0.3 if (c.letter or c.klass or c.standards) else 0.0
    return min(score, 1.0)
