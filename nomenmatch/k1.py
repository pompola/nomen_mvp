"""K1 — компонентный гибрид (п. 5.1–5.2 ТЗ).

(1) разбор запроса на компоненты; (2) выбор шаблона замены (логистическая регрессия по признакам);
(3) подстановка D×t / К / группы / буквы прочности с поправками из истории + бизнес-правило из конфигурации;
(4) оценка уверенности и статус; (5) до top_k вариантов с пояснением.
"""
from __future__ import annotations
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from rapidfuzz import fuzz

from .components import Components, parse, completeness
from .features import feature_doc, masked_text
from .templates import make_template, fill_template
from .textnorm import fmt_num, normalize
from .variants import split_variants

STATUS_ACCEPT, STATUS_CHECK, STATUS_MANUAL = "принять", "проверить", "ручная обработка"


@dataclass
class Candidate:
    text: str
    prob: float
    template_id: int
    kind: str
    missing: list = field(default_factory=list)


@dataclass
class Prediction:
    request: str
    comps: Components
    candidates: list
    confidence: float
    status: str
    reasons: list
    rules: list
    analog: dict | None = None
    sim_max: float = 0.0

    def top_texts(self):
        return [c.text for c in self.candidates]


class K1Model:
    def __init__(self, cfg: dict, C: float | None = None, boost: float | None = None):
        self.cfg = cfg
        self.C = C if C is not None else cfg["model"]["C"]
        self.boost = boost if boost is not None else cfg["rule"]["boost"]
        self.vec = None
        self.lr = None
        self.templates: list[str] = []
        self.template_kind: list[str] = []
        self.dims_map = {}
        self.class_map = {}
        self.letter_map = {}
        self.tau = None            # порог уверенности из валидации (если в config thresholds.tau = null)
        self.train_ids: list[str] = []
        self.train_requests: list[str] = []
        self.train_replacements: list[str] = []
        self.train_masks: list[str] = []
        self.Xtr = None

    # ------------------------------------------------------------------ обучение
    def fit(self, df):
        """df: столбцы src, tgt, row_id (только обучающая часть!)."""
        self.train_ids = list(df.row_id)
        self.seen_dims = set()
        self.tpl_class = defaultdict(Counter)
        self.train_requests = list(df.src)
        self.train_replacements = list(df.tgt)
        tpl_ids, docs = [], []
        tmap: dict[str, int] = {}
        dims_c = defaultdict(Counter)
        cls_c = defaultdict(Counter)
        let_c = defaultdict(Counter)
        for src, tgt in zip(df.src, df.tgt):
            sc = parse(src)
            fv = split_variants(tgt)[0]
            tc = parse(fv, target=True)
            tpl = make_template(tgt, tc)
            if tpl not in tmap:
                tmap[tpl] = len(tmap)
                self.templates.append(tpl)
                self.template_kind.append(tc.kind)
            tpl_ids.append(tmap[tpl])
            if tc.klass:
                self.tpl_class[tmap[tpl]][tc.klass] += 1
            if sc.has_dims:
                self.seen_dims.add((sc.kind, sc.D, sc.t))
            docs.append(feature_doc(src, sc))
            if sc.has_dims and tc.has_dims:
                dims_c[(sc.kind, sc.D, sc.t)][(tc.D, tc.t)] += 1
            if sc.klass and tc.klass:
                cls_c[(sc.kind, sc.klass)][tc.klass] += 1
            if sc.letter and tc.letter:
                let_c[(sc.kind, sc.letter)][tc.letter] += 1
        self.dims_map = self._majority(dims_c, lambda k: (k[1], k[2]))
        self.class_map = self._majority(cls_c, lambda k: k[1])
        self.letter_map = self._majority(let_c, lambda k: k[1])
        self.vec = TfidfVectorizer(token_pattern=r"[\w\.\-/]+", ngram_range=(1, self.cfg["model"]["ngram_max"]),
                                   sublinear_tf=True, min_df=1)
        X = self.vec.fit_transform(docs)
        self.Xtr = X
        self.train_masks = [masked_text(s) for s in df.src]
        y = np.array(tpl_ids)
        self.lr = LogisticRegression(C=self.C, max_iter=4000)
        self.lr.fit(X, y)
        return self

    @staticmethod
    def _majority(counters, ident):
        """Поправка применяется, только если история чаще меняет значение, чем сохраняет его."""
        out = {}
        for key, cnt in counters.items():
            best, n_best = cnt.most_common(1)[0]
            same = cnt.get(ident(key), 0)
            if best != ident(key) and n_best > same:
                out[key] = best
        return out

    # --------------------------------------------------------------- предсказание
    def is_small(self, D):
        b = self.cfg["rule"]["boundary_mm"]
        return D <= b if self.cfg["rule"].get("inclusive", False) else D < b

    def _rule_factor(self, c: Components, rule_enabled: bool):
        """Множители для шаблонов по правилу «электросварная ≤ 530 мм -> бесшовная» (FR-13)."""
        if not rule_enabled or c.kind != "электросварная" or c.D is None:
            return None, None
        want = "бесшовная" if self.is_small(c.D) else "электросварная"
        f = np.array([self.boost if k == want else 1.0 for k in self.template_kind])
        return f, want

    def predict_many(self, requests, rule_enabled=None, tau=None, with_analog=True):
        rule_enabled = self.cfg["rule"]["enabled"] if rule_enabled is None else rule_enabled
        comps = [parse(r) for r in requests]
        docs = [feature_doc(r, c) for r, c in zip(requests, comps)]
        X = self.vec.transform(docs)
        P = self.lr.predict_proba(X)
        sims = (X @ self.Xtr.T).tocsr() if with_analog else None
        out = []
        for i, (req, c) in enumerate(zip(requests, comps)):
            p = P[i].copy()
            sim_row = sims[i].toarray().ravel() if sims is not None else None
            out.append(self._finish(req, c, p, sim_row, rule_enabled, tau))
        return out

    def predict(self, request, **kw):
        return self.predict_many([request], **kw)[0]

    def _finish(self, req, c, p, sim_row, rule_enabled, tau):
        th = self.cfg["thresholds"]
        if tau is None:
            tau = th.get("tau")
        if tau is None:
            tau = self.tau if self.tau is not None else 0.6
        rules, reasons = [], []
        f, want = self._rule_factor(c, rule_enabled)
        if f is not None:
            p = p * f
        p = p / p.sum()
        order = np.argsort(-p)
        cands, seen_txt = [], set()
        imputed = False
        D, t = c.D, c.t
        dm = self.dims_map.get((c.kind, c.D, c.t))
        if dm is not None and (dm[0] != c.D or dm[1] != c.t):
            rules.append(f"размеры по истории замен: {fmt_num(c.D)}×{fmt_num(c.t)} → {fmt_num(dm[0])}×{fmt_num(dm[1])}")
            D, t = dm
        klass = self.class_map.get((c.kind, c.klass), c.klass) if c.klass else None
        letter = self.letter_map.get((c.kind, c.letter), c.letter) if c.letter else None
        sep = self.cfg["output"]["decimal_sep"]
        for j in order[: self.cfg["model"]["top_k"] * 4]:
            k_use = klass
            if k_use is None and self.cfg["model"].get("impute_class", True) and "{K}" in self.templates[j] and self.tpl_class.get(int(j)):
                k_use = self.tpl_class[int(j)].most_common(1)[0][0]
                imputed = True
            txt, missing = fill_template(self.templates[j], D, t, k_use, c.group, letter, sep)
            txt = self._postprocess(txt)
            dup_key = re.sub(r"[\s\-,;]+", "", txt.lower())     # варианты, различающиеся только пробелами/дефисами, — один
            if dup_key in seen_txt:
                continue
            seen_txt.add(dup_key)
            cands.append(Candidate(txt, float(p[j]), int(j), self.template_kind[j], missing))
            if len(cands) >= self.cfg["model"]["top_k"]:
                break
        top = cands[0] if cands else None
        sim_max = float(sim_row.max()) if sim_row is not None and sim_row.size else 1.0
        comp = completeness(c)
        conf = float(top.prob) * (0.5 + 0.5 * comp) if top else 0.0
        if imputed and top and "{K}" in self.templates[top.template_id]:
            conf *= 0.8
            reasons.append("класс прочности в запросе не указан — взят типичный для шаблона замены")
        if c.has_dims and (c.kind, c.D, c.t) not in self.seen_dims:
            conf *= self.cfg["thresholds"].get("unseen_dims_factor", 0.9)
            reasons.append("размер D×t не встречался в истории (возможна корректировка толщины)")
        if top and top.missing:
            conf *= 0.5
            reasons.append("в шаблоне замены нет значений: " + ", ".join(top.missing))
        if f is not None and top is not None and top.kind == want:
            rules.append(f"правило: электросварная {fmt_num(c.D)} мм {'<' if want == 'бесшовная' else '≥'} "
                         f"{self.cfg['rule']['boundary_mm']} мм → {want}")
        # статус
        if c.kind == "другое" or not c.has_dims:
            status = STATUS_MANUAL
            reasons.append("не распознан вид изделия" if c.kind == "другое" else "не найдены размеры D×t")
        elif sim_row is not None and sim_max < th["ood_min_similarity"]:
            status = STATUS_MANUAL
            reasons.append(f"запрос непохож на историю (сходство {sim_max:.2f})")
        elif not top or top.prob < th["manual_min_prob"]:
            status = STATUS_MANUAL
            reasons.append("низкая вероятность лучшего шаблона")
        elif conf >= tau:
            status = STATUS_ACCEPT
        else:
            status = STATUS_CHECK
            reasons.append(f"уверенность {conf:.2f} ниже порога {tau:.2f}")
        analog = self._analog(req, c, sim_row) if sim_row is not None else None
        return Prediction(req, c, cands, conf, status, reasons, rules, analog, sim_max)

    def _postprocess(self, txt):
        for sub in self.cfg.get("standards_substitutions") or []:
            txt = txt.replace(sub["from"], sub["to"])
        if self.cfg["output"].get("abbreviations"):
            txt = txt.replace("бесшовная", "б/ш")
        return txt

    def _analog(self, req, c, sim_row):
        if sim_row is None or sim_row.size == 0:
            return None
        j = int(sim_row.argmax())
        ac = parse(self.train_requests[j])
        checks = {
            "вид изделия": (c.kind == ac.kind),
            "диаметр × толщина": (c.D == ac.D and c.t == ac.t),
            "класс прочности": (c.klass == ac.klass),
            "группа": (c.group == ac.group),
            "внутреннее покрытие": (c.inner_coating == ac.inner_coating),
            "наружное покрытие": (c.outer_coating == ac.outer_coating),
            "нормативные документы": (c.standards == ac.standards and c.ttt == ac.ttt),
        }
        return {"request": self.train_requests[j], "replacement": split_variants(self.train_replacements[j])[0],
                "similarity": float(sim_row[j]), "match": checks}
