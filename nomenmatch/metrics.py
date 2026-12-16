"""Метрики M1–M7 (п. 3.2 ТЗ)."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from .components import parse
from .textnorm import norm_key
from .variants import split_variants


def canon(s: str) -> str:
    """Каноническая запись для сравнения всей строки: без регистра, пробелов; запятая=точка в числах."""
    s = norm_key(s)
    return re.sub(r"(?<=\d),(?=\d)", ".", s)


class Truth:
    """Эталон: разобранный первый вариант замены и множество вариантов."""
    def __init__(self, df: pd.DataFrame):
        self.src = list(df.src)
        self.first = [split_variants(t)[0] for t in df.tgt]
        self.comps = [parse(f, target=True) for f in self.first]
        self.variants = [{canon(v) for v in split_variants(t)} for t in df.tgt]
        self.src_comps = [parse(s) for s in df.src]


def _cands_info(cand_texts):
    """Для списка кандидатов — разобранные первые варианты."""
    out = []
    for t in cand_texts:
        fv = split_variants(t)[0]
        out.append((fv, parse(fv, target=True)))
    return out


def evaluate_candidates(cands: list, truth: Truth, mask=None, has_pred=None) -> dict:
    """cands[i] — список строк-замен (по убыванию уверенности) или [] если метод не дал ответа.
    mask — подвыборка строк; has_pred — только строки, где метод ответил (для B1)."""
    n = len(truth.first)
    sel = np.ones(n, bool) if mask is None else np.array(mask, dtype=bool)
    if has_pred is not None:
        sel &= np.asarray(has_pred, bool)
    idx = np.where(sel)[0]
    res = {"n": int(len(idx))}
    if len(idx) == 0:
        return res
    acc = {k: [] for k in ["type", "dims", "klass", "key_top1", "key_top3", "stds_top1", "full_top1", "full_top3",
                           "letter"]}
    fsc_num = fsc_den = 0
    for i in idx:
        info = _cands_info(cands[i][:3]) if cands[i] else []
        tc = truth.comps[i]
        tk = tc.key
        if not info:
            for k in acc:
                if k != "letter":
                    acc[k].append(False)
            continue
        c0 = info[0][1]
        acc["type"].append(c0.kind == tc.kind)
        acc["dims"].append((c0.D, c0.t) == (tc.D, tc.t))
        acc["klass"].append(c0.klass == tc.klass)
        acc["key_top1"].append(c0.key == tk)
        acc["key_top3"].append(any(ci.key == tk for _, ci in info))
        acc["stds_top1"].append(c0.standards == tc.standards)
        acc["full_top1"].append(canon(info[0][0]) == canon(truth.first[i]))
        acc["full_top3"].append(any(canon(f) in truth.variants[i] for f, _ in info))
        if tc.letter is not None:
            acc["letter"].append(c0.letter == tc.letter)
        sc = truth.src_comps[i]
        if sc.has_dims and (sc.D, sc.t) == (tc.D, tc.t):
            fsc_den += 1
            fsc_num += (c0.D, c0.t) != (sc.D, sc.t)
    for k, v in acc.items():
        if v:
            res[k] = round(100 * float(np.mean(v)), 1)
    res["false_size_change"] = round(100 * fsc_num / fsc_den, 1) if fsc_den else float("nan")
    return res


def subsets(test_df: pd.DataFrame, seen: np.ndarray) -> dict:
    d = {"T-all": np.ones(len(test_df), bool), "T-new": ~seen, "T-seen": seen}
    for sh in sorted(test_df.sheet.unique()):
        d[f"лист «{sh}»"] = (test_df.sheet == sh).values
    D = np.array([(parse(s).D or 0) for s in test_df.src])
    d["D ≤ 530"] = (D <= 530) & (D > 0)
    d["D > 530"] = D > 530
    return d
