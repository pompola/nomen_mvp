"""Шаги конвейера: prepare / tune / train / evaluate / parser-check (FR-05…FR-07, FR-12, FR-15, FR-16)."""
from __future__ import annotations
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from . import __version__
from .baselines import B1Exact, B2Nearest, B3Copy
from .components import parse
from .dataio import (clean_pairs, load_raw_pairs, rpath, split_train_test, DataError)
from .evaluate import (bootstrap_ci, choose_tau, oof_predictions, run_test, tune)
from .k1 import K1Model
from .templates import make_template
from .variants import split_variants


def md_table(df: pd.DataFrame, floatfmt="{:.1f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append("—" if np.isnan(v) else floatfmt.format(v).replace(".", ","))
            else:
                cells.append(str(v).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _dirs(cfg):
    d = {k: rpath(cfg, cfg["paths"][k]) for k in ("processed_dir", "models_dir", "reports_dir")}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def load_pairs(cfg):
    raw, st = load_raw_pairs(cfg)
    pairs, q = clean_pairs(raw)
    q["per_sheet"] = st["per_sheet"]
    return pairs, q


# ------------------------------------------------------------------ prepare
def cmd_prepare(cfg):
    d = _dirs(cfg)
    pairs, q = load_pairs(cfg)
    train, test, seen = split_train_test(pairs, cfg)
    q.update({"train_pairs": len(train), "test_pairs": len(test), "test_seen": int(seen.sum()),
              "test_new": int((~seen).sum())})
    out = pairs.copy()
    comps_s = [parse(s) for s in out.src]
    comps_t = [parse(split_variants(t)[0], target=True) for t in out.tgt]
    out["req_kind"] = [c.kind for c in comps_s]
    out["req_D"], out["req_t"] = [c.D for c in comps_s], [c.t for c in comps_s]
    out["req_class"], out["req_group"] = [c.klass for c in comps_s], [c.group for c in comps_s]
    out["rep_first_variant"] = [split_variants(t)[0] for t in out.tgt]
    out["rep_n_variants"] = [len(split_variants(t)) for t in out.tgt]
    out["rep_kind"], out["rep_D"], out["rep_t"], out["rep_class"] = ([c.kind for c in comps_t], [c.D for c in comps_t],
                                                                       [c.t for c in comps_t], [c.klass for c in comps_t])
    out["template"] = [make_template(t, tc) for t, tc in zip(out.tgt, comps_t)]
    out["is_test"] = out.year == cfg["split"]["test_year"]
    out.drop(columns=["file_row"]).to_csv(d["processed_dir"] / "pairs.csv", index=False, encoding="utf-8-sig")
    tpl = (out.groupby("template").agg(n=("row_id", "size"), years=("year", lambda x: ",".join(map(str, sorted(set(x))))))
           .reset_index().sort_values("n", ascending=False))
    tpl.to_csv(d["processed_dir"] / "templates.csv", index=False, encoding="utf-8-sig")
    q["unique_templates"] = int(len(tpl))
    tr_tpl = set(out[out.year == cfg["split"]["train_year"]].template)
    te_df = out[out.year == cfg["split"]["test_year"]]
    q["templates_train"] = len(tr_tpl)
    q["templates_test_seen_share"] = round(100 * float(te_df.template.isin(tr_tpl).mean()), 1)
    q["templates_test_seen_share_new"] = round(100 * float(te_df[~seen].template.isin(tr_tpl).mean()), 1)
    q["diam_le_530_share"] = round(100 * float((out.req_D.dropna() <= 530).mean()), 1)
    (d["processed_dir"] / "quality_report.json").write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")
    md = f"""# Отчёт о качестве данных (FR-05)

Версия MVP: {__version__}. Файлы: {', '.join(f['name'] for f in cfg['files'])}.

| Показатель | Значение |
|---|---|
| Строк в листах «НГП» и «ОБС, НКТ» (сырых) | {q['raw_rows']} |
| Полностью пустых строк (удалено) | {q['empty_rows']} |
| Строк без замены (удалено) | {q['no_replacement_rows']} |
| Строк после очистки | {q['clean_rows']} |
| Уникальных пар «запрос → замена» (в пределах года) | {q['unique_pairs']} (2022 — {q['unique_pairs_by_year'][2022]}, 2023 — {q['unique_pairs_by_year'][2023]}) |
| Уникальных наименований клиента (по сырым строкам) | {q['unique_requests_raw']} |
| Строк с несколькими вариантами замены | {q['multi_variant_rows']} ({100*q['multi_variant_rows']/q['clean_rows']:.1f} %) |
| Ячеек со склеенными вариантами | {q['glued_variant_cells']} |
| Замен с пробелами в конце | {q['tgt_trailing_spaces']} |
| Пар, где замена совпадает с запросом | {q['tgt_equals_src']} |
| Доля запросов со ссылкой на ТТТ | {100*q['has_ttt_share']:.1f} % |
| Доля пар с D ≤ 530 мм | {q['diam_le_530_share']} % |
| Обучающая выборка (год {cfg['split']['train_year']}) | {q['train_pairs']} пар |
| Тестовая выборка (год {cfg['split']['test_year']}) | {q['test_pairs']} пар: T-new — {q['test_new']}, T-seen — {q['test_seen']} |
| Уникальных шаблонов замены (все годы / обучение) | {q['unique_templates']} / {q['templates_train']} |
| Тестовых пар, чей шаблон есть в обучении | {q['templates_test_seen_share']} % (T-new: {q['templates_test_seen_share_new']} %) |

Строк по листам: {json.dumps(q['per_sheet'], ensure_ascii=False)}.
"""
    (d["processed_dir"] / "quality_report.md").write_text(md, encoding="utf-8")
    print(md)
    return q


# ---------------------------------------------------------------------- tune
def cmd_tune(cfg):
    d = _dirs(cfg)
    pairs, _ = load_pairs(cfg)
    train, _, _ = split_train_test(pairs, cfg)
    grid, C, boost = tune(train, cfg)
    grid.to_csv(d["reports_dir"] / "tuning_grid.csv", index=False, encoding="utf-8-sig")
    preds = oof_predictions(train, cfg, C, boost)
    tau = choose_tau(preds, train, cfg)
    params = {"C": C, "boost": boost, **tau, "cv_folds": cfg["split"]["cv_folds"], "train_pairs": len(train)}
    (d["models_dir"] / "tuned_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Подобрано на валидации (GroupKFold, только обучающая выборка):", params)
    return params


def _params(cfg, d):
    f = d["models_dir"] / "tuned_params.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {"C": cfg["model"]["C"], "boost": cfg["rule"]["boost"], "tau": None}


# --------------------------------------------------------------------- train
def cmd_train(cfg, final=False):
    d = _dirs(cfg)
    pairs, _ = load_pairs(cfg)
    train, test, _ = split_train_test(pairs, cfg)
    prm = _params(cfg, d)
    data = pairs if final else train
    m = K1Model(cfg, C=prm["C"], boost=prm["boost"]).fit(data)
    m.tau = prm.get("tau")
    m.meta = {"version": __version__, "final": final, "years": sorted(set(map(int, data.year))), "n_pairs": len(data),
              "params": prm, "trained": time.strftime("%Y-%m-%d %H:%M:%S")}
    name = "k1_final.joblib" if final else "k1_eval.joblib"
    joblib.dump(m, d["models_dir"] / name)
    print(f"Модель сохранена: {d['models_dir'] / name} (пар: {len(data)}, шаблонов: {len(m.templates)}, C={m.C}, boost={m.boost}, tau={m.tau})")
    return m


def load_model(cfg, final=True):
    d = _dirs(cfg)
    f = d["models_dir"] / ("k1_final.joblib" if final else "k1_eval.joblib")
    if not f.exists():
        raise DataError(f"Не найдена обученная модель {f.name}. Выполните: python -m nomenmatch train" + (" --final" if final else ""))
    m = joblib.load(f)
    m.cfg = cfg          # правила и пороги берутся из актуального config.yaml (NFR-09)
    return m


# ------------------------------------------------------------------ evaluate
THRESH = [
    ("M1", "Ключевые параметры, Top-1", "key_top1", {"T-all": 85, "T-new": 80}),
    ("M2", "Ключевые параметры, Top-3", "key_top3", {"T-all": 90, "T-new": 85}),
    ("M3", "Состав ГОСТ/ТУ, Top-1", "stds_top1", {"T-all": 88}),
]


def cmd_evaluate(cfg):
    d = _dirs(cfg)
    pairs, _ = load_pairs(cfg)
    train, test, seen = split_train_test(pairs, cfg)
    model = load_model(cfg, final=False)
    # защита от утечки (FR-15): модель обучена только на обучающей выборке
    test_ids, train_ids = set(test.row_id), set(model.train_ids)
    if test_ids & train_ids:
        raise DataError("Обнаружена утечка: строки тестовой выборки есть в обучающих данных модели.")
    bl = {"B1": B1Exact().fit(train), "B2": B2Nearest().fit(train), "B3": B3Copy(cfg).fit(train)}
    metrics, errors, preds = run_test(model, bl, test, seen, cfg)
    ok = metrics.attrs["k1_ok"]
    from .metrics import subsets
    subs = subsets(test, seen)
    ci_rows = []
    for sname in ("T-all", "T-new", "T-seen"):
        lo, hi = bootstrap_ci(ok, subs[sname])
        ci_rows.append({"subset": sname, "M1 (K1), %": round(100 * ok[subs[sname]].mean(), 1), "95 % ДИ (bootstrap)": f"{lo}–{hi}".replace(".", ",")})
    ci = pd.DataFrame(ci_rows)
    metrics.to_csv(d["reports_dir"] / "metrics.csv", index=False, encoding="utf-8-sig")
    errors.to_csv(d["reports_dir"] / "errors.csv", index=False, encoding="utf-8-sig")
    ci.to_csv(d["reports_dir"] / "m1_confidence_intervals.csv", index=False, encoding="utf-8-sig")

    def val(method, subset, metric):
        r = metrics[(metrics.method == method) & (metrics.subset == subset) & (metrics.metric == metric)]
        return float(r.value.iloc[0]) if len(r) else float("nan")

    # сводка M1–M7
    lines = ["# Метрики на тесте (обучение — 2022, тест — 2023)", "",
             f"Модель: {model.meta['version']}, C={model.C}, boost={model.boost}, tau={model.tau}. "
             f"Тест: {len(test)} пар (T-new {int((~seen).sum())}, T-seen {int(seen.sum())}).", ""]
    rows = []
    for code, name, key, thr in THRESH:
        for sub, th in thr.items():
            v = val("K1", sub, key)
            rows.append({"Код": code, "Метрика": name, "Подвыборка": sub, "Порог": f"≥ {th} %", "K1": v,
                         "B2": val("B2", sub, key), "B3": val("B3", sub, key), "Статус": "выполнено" if v >= th else "НЕ выполнено"})
    v = val("K1", "T-all", "false_size_change")
    rows.append({"Код": "M4", "Метрика": "Ложное изменение размеров", "Подвыборка": "T-all", "Порог": "≤ 3 %", "K1": v,
                 "B2": val("B2", "T-all", "false_size_change"), "B3": val("B3", "T-all", "false_size_change"),
                 "Статус": "выполнено" if v <= 3 else "НЕ выполнено"})
    cov, prec = val("K1", "T-all", "M5_coverage"), val("K1", "T-all", "M5_precision")
    rows.append({"Код": "M5", "Метрика": "Точность при статусе «принять» (охват)", "Подвыборка": "T-all", "Порог": "≥ 95 % при охвате ≥ 50 %",
                 "K1": prec, "B2": float("nan"), "B3": float("nan"),
                 "Статус": ("выполнено" if (prec >= 95 and cov >= 50) else "НЕ выполнено") + f"; охват {cov:.1f} %".replace(".", ",")})
    summ = pd.DataFrame(rows)
    summ.to_csv(d["reports_dir"] / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    lines += [md_table(summ), "", "## Доверительные интервалы M1", "", md_table(ci), ""]
    full = metrics[metrics.metric.isin(["n", "type", "dims", "klass", "key_top1", "key_top3", "stds_top1", "full_top1",
                                        "full_top3", "false_size_change", "letter", "M5_coverage", "M5_precision"])]
    wide = full.pivot_table(index=["method", "subset"], columns="metric", values="value").reset_index()
    order = [c for c in ["method", "subset", "n", "type", "dims", "klass", "key_top1", "key_top3", "stds_top1", "full_top1",
                         "full_top3", "false_size_change", "letter", "M5_coverage", "M5_precision"] if c in wide.columns]
    wide = wide[order]
    wide.to_csv(d["reports_dir"] / "metrics_wide.csv", index=False, encoding="utf-8-sig")
    lines += ["## Полная таблица (M7 — разрезы по подвыборкам и листам)", "",
              "Столбцы: type — вид изделия; dims — D×t; klass — класс К; key_top1/key_top3 — ключевые параметры (Top-1/Top-3); "
              "stds_top1 — состав ГОСТ/ТУ; full_* — совпадение всей строки (справочно); false_size_change — ложное изменение размеров; "
              "letter — группа прочности (буква) для обсадных/НКТ; M5_* — автопринятие.", "",
              md_table(wide.sort_values(["subset", "method"]).reset_index(drop=True)), ""]
    (d["reports_dir"] / "metrics.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:30]))
    _cv_all_years(cfg, pairs, model, d)
    try:
        _plot(wide, d["reports_dir"] / "fig_key_accuracy.png")
    except Exception as e:  # график необязателен
        print("график не построен:", e)
    return summ, wide


def _cv_all_years(cfg, pairs, model, d):
    """Дополнительно (не критерий приёмки): кросс-валидация по группам на 2022+2023 — что достижимо,
    когда стандарты 2023 г. присутствуют в обучении (оценка для финальной модели)."""
    from .metrics import Truth, evaluate_candidates
    from .k1 import STATUS_ACCEPT
    from .evaluate import _first_key
    preds = oof_predictions(pairs, cfg, model.C, model.boost)
    truth = Truth(pairs)
    cands = [p.top_texts() for p in preds]
    rows = []
    ok = np.array([bool(p.candidates) and _first_key(p) == truth.comps[i].key for i, p in enumerate(preds)])
    acc = np.array([(p.confidence >= model.tau) and p.status != "ручная обработка" for p in preds])
    for name, mask in [("2022+2023", np.ones(len(pairs), bool)), ("2022", (pairs.year == 2022).values), ("2023", (pairs.year == 2023).values)]:
        r = evaluate_candidates(cands, truth, mask)
        a = acc & mask
        r.update({"M5_coverage": round(100 * a.sum() / mask.sum(), 1), "M5_precision": round(100 * ok[a].mean(), 1) if a.any() else float("nan")})
        rows.append({"подвыборка": name, **{k: r.get(k) for k in ["n", "key_top1", "key_top3", "stds_top1", "false_size_change", "M5_coverage", "M5_precision"]}})
    df = pd.DataFrame(rows)
    df.to_csv(d["reports_dir"] / "metrics_cv_all_years.csv", index=False, encoding="utf-8-sig")
    txt = ("# Дополнительно: кросс-валидация по группам на 2022 + 2023 (справочно)\n\n"
           "Не является критерием приёмки. Показывает, что достижимо, когда стандарты 2023 г. присутствуют в обучении "
           "(так обучается финальная модель). Наименования одной группы не попадают одновременно в обучение и проверку.\n\n"
           + md_table(df) + "\n")
    (d["reports_dir"] / "metrics_cv_all_years.md").write_text(txt, encoding="utf-8")
    print(txt)


def _plot(wide, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    subs = ["T-all", "T-new", "T-seen"]
    methods = ["B2", "B3", "K1"]
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.25
    for i, m in enumerate(methods):
        vals = [float(wide[(wide.method == m) & (wide.subset == s)].key_top1.iloc[0]) for s in subs]
        ax.bar(np.arange(len(subs)) + i * w, vals, w, label=m)
    ax.set_xticks(np.arange(len(subs)) + w)
    ax.set_xticklabels(subs)
    ax.set_ylabel("Ключевые параметры, Top-1, %")
    ax.axhline(85, ls="--", c="gray", lw=0.8)
    ax.legend()
    ax.set_title("M1: сравнение методов на тесте (2023)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# -------------------------------------------------------------- parser check
def cmd_parser_check(cfg):
    d = _dirs(cfg)
    f = rpath(cfg, cfg["paths"]["labeled_parser_gold"])
    if not f.exists():
        raise DataError(f"Не найдена эталонная разметка {f}")
    gold = pd.read_csv(f, encoding="utf-8-sig")
    rows = []
    comps = [parse(s) for s in gold.src]
    for col, getter in [("kind", lambda c: c.kind), ("D", lambda c: c.D), ("t", lambda c: c.t),
                        ("klass", lambda c: c.klass), ("group", lambda c: c.group)]:
        m = gold[col].notna().values
        got = [getter(c) for c in comps]
        ok = [(str(float(g)) == str(float(x)) if col in ("D", "t", "group") and x is not None else str(g) == str(x))
              for g, x in zip(gold[col], got)]
        ok = np.array(ok)
        rows.append({"Компонент": {"kind": "тип", "D": "D", "t": "t", "klass": "класс К", "group": "группа"}[col],
                     "Строк с компонентом": int(m.sum()), "Верно": int(ok[m].sum()), "Точность, %": round(100 * ok[m].mean(), 1)})
    res = pd.DataFrame(rows)
    first = rpath(cfg, "data/labeled/parser_prelabels_first_pass.csv")
    txt = ["# M6 — проверка парсера на эталонной разметке (100 строк)", "",
           f"Эталон: `{f.name}` (30 строк «Расчет НМЦ», 40 — тест 2023, 30 — обучение 2022).", "", md_table(res), ""]
    if first.exists():
        fp = pd.read_csv(first, encoding="utf-8-sig")
        r2 = []
        for col in ["kind", "D", "t", "klass", "group"]:
            m = gold[col].notna().values
            same = (fp[col].astype(str).values == gold[col].astype(str).values)
            r2.append({"Компонент": col, "Строк с компонентом": int(m.sum()), "Точность первого прогона, %": round(100 * same[m].mean(), 1)})
        txt += ["## Первый прогон парсера (до правок по результатам ручной проверки)", "", md_table(pd.DataFrame(r2)), "",
                "Ручная проверка выявила пропуск группы в записях вида «электросварная 2 426х10», «К52-4», «И4-…», "
                "неопределённый вид у «Труба 273х8 ГОСТ 8732-78» и ложные «размеры» у бурильных труб (89х89, OD 121/ID 51х35). "
                "Парсер исправлен; результат после правок на этой же выборке не является независимой оценкой.", ""]
    (d["reports_dir"] / "parser_check.md").write_text("\n".join(txt), encoding="utf-8")
    res.to_csv(d["reports_dir"] / "parser_check.csv", index=False, encoding="utf-8-sig")
    print("\n".join(txt[:12]))
    return res
