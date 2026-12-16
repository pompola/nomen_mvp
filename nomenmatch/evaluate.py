"""Оценка на тесте, подбор параметров на валидации, пороги (п. 4.4, M1–M7, FR-06/07/12/15)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from .baselines import B1Exact, B2Nearest, B3Copy
from .k1 import K1Model, STATUS_ACCEPT, STATUS_MANUAL
from .metrics import Truth, evaluate_candidates, subsets


def oof_predictions(train: pd.DataFrame, cfg: dict, C: float, boost: float, rule_enabled=None):
    """Предсказания K1 вне обучающей части: GroupKFold по нормализованному наименованию (п. 4.4)."""
    gkf = GroupKFold(n_splits=cfg["split"]["cv_folds"])
    preds = [None] * len(train)
    for tr_idx, va_idx in gkf.split(train, groups=train.src_key):
        m = K1Model(cfg, C=C, boost=boost).fit(train.iloc[tr_idx])
        ps = m.predict_many(list(train.iloc[va_idx].src), rule_enabled=rule_enabled, with_analog=False)
        for i, p in zip(va_idx, ps):
            preds[i] = p
    return preds


def score_oof(preds, train):
    truth = Truth(train)
    cands = [p.top_texts() for p in preds]
    r = evaluate_candidates(cands, truth)
    return r


def tune(train: pd.DataFrame, cfg: dict, Cs=(1, 3, 10, 30, 100), boosts=(1, 2, 3, 5, 10, 30)):
    """Подбор C и boost по кросс-валидации на обучающей части (тест не используется)."""
    rows = []
    for C in Cs:
        for b in boosts:
            preds = oof_predictions(train, cfg, C, b)
            r = score_oof(preds, train)
            rows.append({"C": C, "boost": b, **{k: r[k] for k in ("key_top1", "key_top3", "stds_top1", "type", "dims")}})
    df = pd.DataFrame(rows)
    df["score"] = df.key_top1 + df.stds_top1
    top = df.score.max()
    plateau = df[df.score >= top - 0.6]            # разница в пределах шума -> берём более простую настройку
    best = plateau.sort_values(["boost", "C"]).iloc[0]
    return df, float(best.C), float(best.boost)


def choose_tau(preds, train, cfg):
    """Порог уверенности τ (M5): наибольший охват при точности по ключевым параметрам ≥ цели."""
    truth = Truth(train)
    ok = []
    for i, p in enumerate(preds):
        tc = truth.comps[i]
        ok.append(bool(p.candidates) and _first_key(p) == tc.key)
    conf = np.array([p.confidence if p.status != STATUS_MANUAL else -1 for p in preds])
    ok = np.array(ok)
    tgt_p = cfg["thresholds"]["target_precision"]
    best = None
    for tau in sorted(set(np.round(conf[conf >= 0], 4))):
        sel = conf >= tau
        cov = sel.mean()
        prec = ok[sel].mean() if sel.any() else 0
        if prec >= tgt_p and (best is None or cov > best[1]):
            best = (float(tau), float(cov), float(prec))
    if best is None:  # цель недостижима — берём порог с точностью максимально близкой к цели при охвате ≥ 20 %
        cand = []
        for tau in sorted(set(np.round(conf[conf >= 0], 4))):
            sel = conf >= tau
            if sel.mean() >= 0.2:
                cand.append((float(ok[sel].mean()), float(tau), float(sel.mean())))
        pr, tau, cov = max(cand) if cand else (0, 1.0, 0)
        best = (tau, cov, pr)
    return {"tau": best[0], "coverage_oof": best[1], "precision_oof": best[2]}


def _first_key(p):
    from .components import parse
    from .variants import split_variants
    return parse(split_variants(p.candidates[0].text)[0], target=True).key


def run_test(model: K1Model, baselines: dict, test: pd.DataFrame, seen: np.ndarray, cfg: dict):
    """Единственная финальная оценка на тесте: возвращает таблицу метрик и ошибки K1."""
    truth = Truth(test)
    subs = subsets(test, seen)
    reqs = list(test.src)
    rows = []

    def add(method, preds_cands, has_pred=None):
        for sname, mask in subs.items():
            r = evaluate_candidates(preds_cands, truth, mask, has_pred)
            for k, v in r.items():
                rows.append({"method": method, "subset": sname, "metric": k, "value": v})
    # бейзлайны
    b1 = baselines["B1"].predict(reqs)
    add("B1 (только найденные в истории)", b1, has_pred=[bool(c) for c in b1])
    add("B2", baselines["B2"].predict(reqs))
    add("B3", baselines["B3"].predict(reqs))
    # K1
    preds = model.predict_many(reqs)
    cands = [p.top_texts() for p in preds]
    add("K1", cands)
    # M5: автопринятие
    acc = np.array([p.status == STATUS_ACCEPT for p in preds])
    ok = np.array([bool(p.candidates) and _first_key(p) == truth.comps[i].key for i, p in enumerate(preds)])
    for sname, mask in subs.items():
        m = np.asarray(mask, bool)
        a = acc & m
        rows.append({"method": "K1", "subset": sname, "metric": "M5_coverage", "value": round(100 * a.sum() / max(m.sum(), 1), 1)})
        rows.append({"method": "K1", "subset": sname, "metric": "M5_precision",
                     "value": round(100 * ok[a].mean(), 1) if a.any() else float("nan")})
        for st in ("принять", "проверить", "ручная обработка"):
            rows.append({"method": "K1", "subset": sname, "metric": f"доля статуса «{st}»",
                         "value": round(100 * np.mean([p.status == st for p, mm in zip(preds, m) if mm]), 1)})
    metrics = pd.DataFrame(rows)
    # ошибки K1
    err = []
    for i, p in enumerate(preds):
        if not (p.candidates and _first_key(p) == truth.comps[i].key):
            err.append({"row_id": test.row_id[i], "sheet": test.sheet[i], "T-new": not seen[i], "request": test.src[i],
                        "truth_first": truth.first[i], "pred_top1": p.candidates[0].text if p.candidates else "",
                        "status": p.status, "confidence": round(p.confidence, 3)})
    metrics.attrs["k1_ok"] = ok
    return metrics, pd.DataFrame(err), preds


def bootstrap_ci(ok: np.ndarray, mask: np.ndarray, n_boot=2000, seed=42):
    """95 % доверительный интервал доли верных ответов (R1)."""
    rng = np.random.RandomState(seed)
    x = ok[np.asarray(mask, bool)].astype(float)
    if len(x) == 0:
        return float("nan"), float("nan")
    means = [rng.choice(x, len(x)).mean() for _ in range(n_boot)]
    return round(100 * float(np.percentile(means, 2.5)), 1), round(100 * float(np.percentile(means, 97.5)), 1)
