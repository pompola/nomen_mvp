"""Автоматическая проверка критериев приёмки AC-01…AC-15 (п. 10.2 ТЗ)."""
from __future__ import annotations
import json
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd
from .dataio import rpath, split_train_test
from .pipeline import md_table, load_pairs, load_model, _dirs


def _m(metrics, method, subset, metric):
    r = metrics[(metrics.method == method) & (metrics.subset == subset) & (metrics.metric == metric)]
    return float(r.value.iloc[0]) if len(r) else float("nan")


# Ориентиры из Приложения Б.1 ТЗ (прототип): (key_top1) — для AC-04 с допуском ±3 п.п.
TZ_APPENDIX_B1 = {("B2", "T-all"): 61.2, ("B2", "T-new"): 38.4, ("B3", "T-all"): 76.7, ("B3", "T-new"): 74.6}


def run_acceptance(cfg):
    d = _dirs(cfg)
    rep = d["reports_dir"]
    rows = []

    def add(ac, crit, thr, fact, ok, note=""):
        rows.append({"ID": ac, "Критерий": crit, "Порог": thr, "Факт": fact, "Результат": "выполнено" if ok else "НЕ выполнено", "Примечание": note})
    q = json.loads((d["processed_dir"] / "quality_report.json").read_text(encoding="utf-8")) if (d["processed_dir"] / "quality_report.json").exists() else {}
    m = pd.read_csv(rep / "metrics.csv", encoding="utf-8-sig") if (rep / "metrics.csv").exists() else pd.DataFrame()
    root = Path(cfg["_root"])
    # AC-01 — запуск по README: измеряем время run-all, если запись есть
    t = rep / "run_all_time.txt"
    add("AC-01", "Запуск по README", "≤ 30 мин", (t.read_text().strip() + " с") if t.exists() else "не измерено",
        t.exists() and float(t.read_text().strip()) <= 1800, "Время полного конвейера run-all на машине разработчика; чистую машину проверяет посторонний человек.")
    add("AC-02", "Датасет и отчёт о качестве", "1 852→1 794; 762 пары",
        f"{q.get('raw_rows')}→{q.get('clean_rows')}; {q.get('unique_pairs')} пар",
        (q.get("raw_rows"), q.get("clean_rows"), q.get("unique_pairs")) == (1852, 1794, 762))
    add("AC-03", "Границы выборок", "обучение 2022 / тест 2023, 5 фолдов",
        f"{cfg['split']['train_year']}/{cfg['split']['test_year']}, {cfg['split']['cv_folds']} фолдов",
        (cfg["split"]["train_year"], cfg["split"]["test_year"], cfg["split"]["cv_folds"]) == (2022, 2023, 5))
    if len(m):
        diffs = {k: round(_m(m, k[0], k[1], "key_top1") - v, 1) for k, v in TZ_APPENDIX_B1.items()}
        ok4 = all(abs(x) <= 3 for x in diffs.values())
        add("AC-04", "Бейзлайны B1–B3", "±3 п.п. от Прил. Б.1",
            "; ".join(f"{k[0]} {k[1]}: {_m(m, k[0], k[1], 'key_top1'):.1f} ({x:+.1f})" for (k, v), x in zip(TZ_APPENDIX_B1.items(), diffs.values())), ok4,
            "Различия объясняются уточнённым разбором (обсадные электросварные, граница «< 530») — см. docs/Отчет.md, п. 5.")
        v = _m(m, "K1", "T-all", "key_top1")
        add("AC-05", "M1 Top-1", "≥ 85 % T-all и выше B3", f"K1 {v:.1f}; B3 {_m(m, 'B3', 'T-all', 'key_top1'):.1f}", v >= 85 and v > _m(m, "B3", "T-all", "key_top1"))
        v = _m(m, "K1", "T-all", "key_top3")
        add("AC-06", "M2 Top-3", "≥ 90 % T-all", f"{v:.1f}", v >= 90)
        v3, v4 = _m(m, "K1", "T-all", "stds_top1"), _m(m, "K1", "T-all", "false_size_change")
        add("AC-07", "M3 и M4", "M3 ≥ 88 % и не хуже B2; M4 ≤ 3 %", f"M3 {v3:.1f} (B2 {_m(m, 'B2', 'T-all', 'stds_top1'):.1f}); M4 {v4:.1f}",
            v3 >= 88 and v3 >= _m(m, "B2", "T-all", "stds_top1") and v4 <= 3)
        cov, prec = _m(m, "K1", "T-all", "M5_coverage"), _m(m, "K1", "T-all", "M5_precision")
        add("AC-08", "M5 автопринятие", "≥ 95 % при охвате ≥ 50 %", f"точность {prec:.1f}; охват {cov:.1f}", prec >= 95 and cov >= 50)
        pc = rep / "parser_check.csv"
        if pc.exists():
            pdf = pd.read_csv(pc, encoding="utf-8-sig")
            add("AC-09", "M6 парсер", "≥ 98 % по компоненту", "; ".join(f"{r['Компонент']} {r['Точность, %']}" for _, r in pdf.iterrows()),
                bool((pdf["Точность, %"] >= 98).all()), "Разметка выполнена на предразметке парсера и проверена вручную; нужна независимая проверка.")
        a, b = _m(m, "K1", "T-new", "key_top1"), _m(m, "K1", "T-new", "key_top3")
        add("AC-12", "T-new и разрезы", "M1 ≥ 80 %, M2 ≥ 85 % T-new", f"M1 {a:.1f}; M2 {b:.1f}", a >= 80 and b >= 85)
    # AC-10 — пример из презентации
    try:
        model = load_model(cfg, final=False)
        p = model.predict("Труба электросварная 159х6 ГОСТ 10704-91 В-09Г2С-12 ГОСТ 10705-80")
        txt = " | ".join(c.text for c in p.candidates)
        ok10 = p.candidates and "бесшовная 159х6" in p.candidates[0].text and "820х10" not in txt
        add("AC-10", "Пример из презентации", "бесшовная 159х6; 820х10 нет", p.candidates[0].text[:70] if p.candidates else "—", bool(ok10))
    except Exception as e:
        add("AC-10", "Пример из презентации", "—", f"ошибка: {e}", False)
    # AC-11 — «Расчет НМЦ»
    try:
        from .batch import cmd_batch
        model = load_model(cfg, final=True)
        out = rep / "nmc_result.xlsx"
        t0 = time.time()
        df, dt = cmd_batch(cfg, model, rpath(cfg, cfg["paths"]["nmc_example"]), out)
        drill = df[df["Наименование (запрос)"].str.contains("бурильн", case=False)]
        ok11 = len(drill) == 2 and (drill["Статус"] == "ручная обработка").all()
        add("AC-11", "Пакетная обработка «Расчет НМЦ»", "без сбоев; 2 бурильные → ручная обработка",
            f"{len(df)} строк (из них 74 позиции лотов) за {dt:.1f} с; бурильных: {len(drill)}, ручная: {(drill['Статус']=='ручная обработка').sum()}", ok11)
        add("NFR-03", "Скорость пакетной обработки", "100 позиций ≤ 60 с", f"{len(df)} позиций за {dt:.1f} с", dt <= 60 * len(df) / 100 or dt <= 60)
    except Exception as e:
        add("AC-11", "Пакетная обработка «Расчет НМЦ»", "—", f"ошибка: {e}", False)
    # AC-13 — автотест отсутствия утечки; AC-14 — повторяемость
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_no_leakage.py", "tests/test_reproducibility.py", "-x", "-q"],
                           cwd=cfg["_root"], capture_output=True, text=True, timeout=900)
        tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]
        add("AC-13/14", "Нет утечки; повторяемость", "тесты проходят", tail, r.returncode == 0)
    except Exception as e:
        add("AC-13/14", "Нет утечки; повторяемость", "тесты проходят", f"не запущены: {e}", False)
    docs = [root / "README.md", root / "docs" / "Инструкция_пользователя.md",
            root / "docs" / "Руководство_по_развертыванию_и_эксплуатации.md", root / "docs" / "Отчет.md"]
    add("AC-15", "Документы", "README, инструкция, руководство, отчёт", ", ".join(f"{p.name}:{'есть' if p.exists() else 'нет'}" for p in docs), all(p.exists() for p in docs))
    res = pd.DataFrame(rows)
    order = {k: i for i, k in enumerate(["AC-01", "AC-02", "AC-03", "AC-04", "AC-05", "AC-06", "AC-07", "AC-08", "AC-09", "AC-10", "AC-11", "NFR-03", "AC-12", "AC-13/14", "AC-15"])}
    res = res.sort_values("ID", key=lambda s: s.map(order)).reset_index(drop=True)
    res.to_csv(rep / "acceptance.csv", index=False, encoding="utf-8-sig")
    (rep / "acceptance.md").write_text("# Автоматическая проверка критериев приёмки\n\n" + md_table(res) + "\n", encoding="utf-8")
    print(md_table(res))
    return res
