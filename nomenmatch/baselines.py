"""Бейзлайны B1–B3 (п. 5.2 ТЗ)."""
from __future__ import annotations
from collections import Counter, defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .components import parse
from .textnorm import norm_key, fmt_num
from .variants import split_variants


class B1Exact:
    """Точный поиск: нормализованное наименование найдено в истории — самая частая замена."""
    name = "B1"

    def fit(self, df):
        d = defaultdict(Counter)
        for k, t in zip(df.src_key, df.tgt):
            d[k][split_variants(t)[0]] += 1
        self.d = d
        return self

    def predict(self, requests):
        out = []
        for r in requests:
            c = self.d.get(norm_key(r))
            out.append([t for t, _ in c.most_common(3)] if c else [])
        return out


class B2Nearest:
    """Ближайший сосед по тексту: TF-IDF по символьным n-граммам (2–4)."""
    name = "B2"

    def fit(self, df):
        self.src = [norm_key(s) for s in df.src]
        self.rep = [split_variants(t)[0] for t in df.tgt]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.X = self.vec.fit_transform(self.src)
        return self

    def predict(self, requests):
        Q = self.vec.transform([norm_key(r) for r in requests])
        S = (Q @ self.X.T).toarray()
        out = []
        for row in S:
            cands, seen = [], set()
            for j in np.argsort(-row):
                if self.rep[j] in seen:
                    continue
                seen.add(self.rep[j])
                cands.append(self.rep[j])
                if len(cands) == 3:
                    break
            out.append(cands)
        return out


class B3Copy:
    """Копирование типа, D×t и класса из запроса + правило «электросварная ≤ 530 мм -> бесшовная»;
    нормативные документы не подбираются."""
    name = "B3"

    def __init__(self, cfg):
        self.boundary = cfg["rule"]["boundary_mm"]
        self.inclusive = cfg["rule"].get("inclusive", False)
        self.rule = cfg["rule"]["enabled"]

    def fit(self, df):
        return self

    def predict(self, requests):
        out = []
        for r in requests:
            c = parse(r)
            kind = c.kind
            if self.rule and kind == "электросварная" and c.D is not None and \
                    (c.D <= self.boundary if self.inclusive else c.D < self.boundary):
                kind = "бесшовная"
            name = {"бесшовная": "Труба бесшовная", "электросварная": "Труба электросварная", "обсадная": "Труба обсадная",
                    "НКТ": "Труба НКТ", "НКМ": "Труба НКМ"}.get(kind, "Труба")
            txt = f"{name} {fmt_num(c.D)}х{fmt_num(c.t)}" if c.has_dims else name
            if c.klass:
                txt += f"-{c.klass}"
            out.append([txt])
        return out
