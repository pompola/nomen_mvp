"""Командная строка: python -m nomenmatch <команда> (FR-07, FR-08, FR-09, FR-16)."""
from __future__ import annotations
import argparse
import sys
import json
import time
from pathlib import Path
from .dataio import DataError, load_config, rpath
from .textnorm import fmt_num


def _print_prediction(p):
    c = p.comps
    print(f"Запрос: {p.request}")
    print(f"  Распознано: вид={c.kind}{' ('+c.subkind+')' if c.subkind else ''}; D×t={fmt_num(c.D)}×{fmt_num(c.t)}; "
          f"класс={c.klass or '—'}; группа={c.group if c.group is not None else '—'}"
          + (f"; группа прочности={c.letter}" if c.letter else "")
          + (f"; ТТТ={c.ttt}" if c.ttt else "") + (f"; стандарты={sorted(c.standards)}" if c.standards else ""))
    print(f"  Статус: {p.status.upper()}   уверенность: {p.confidence:.2f}")
    for i, cand in enumerate(p.candidates, 1):
        print(f"  Замена {i} (p={cand.prob:.2f}): {cand.text}")
    if not p.candidates:
        print("  Замена не сформирована — требуется ручная обработка.")
    for r in p.rules:
        print(f"  • {r}")
    for r in p.reasons:
        print(f"  ! {r}")
    if p.analog:
        a = p.analog
        marks = ", ".join(("✓ " if v else "✗ ") + k for k, v in a["match"].items())
        print(f"  Ближайший по формулировке запрос из истории (сходство {a['similarity']:.2f}): {a['request'][:120]}")
        print(f"    его замена: {a['replacement'][:120]}")
        print(f"    сравнение компонентов: {marks}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nomenmatch", description="Подбор замен номенклатуры труб по запросу клиента (MVP)")
    ap.add_argument("--config", default="config.yaml", help="путь к config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="прочитать и очистить данные, построить шаблоны, отчёт о качестве")
    sub.add_parser("tune", help="подбор параметров и порога tau по кросс-валидации (только обучающая выборка)")
    t = sub.add_parser("train", help="обучить модель K1")
    t.add_argument("--final", action="store_true", help="обучить на всех годах (для поставки); иначе — только на обучающем годе")
    sub.add_parser("evaluate", help="единая оценка на тесте: B1–B3 и K1, метрики M1–M7")
    sub.add_parser("parser-check", help="M6: точность парсера на эталонной разметке")
    sub.add_parser("acceptance", help="автоматическая проверка критериев приёмки AC-01…AC-15")
    p = sub.add_parser("predict", help="замена для одной строки")
    p.add_argument("--text", required=True, help="наименование МТР из запроса клиента")
    p.add_argument("--no-rule", action="store_true", help="выключить правило «электросварная < 530 мм → бесшовная»")
    p.add_argument("--eval-model", action="store_true", help="использовать модель, обученную только на 2022 г.")
    b = sub.add_parser("batch", help="пакетная обработка Excel/CSV")
    b.add_argument("--input", required=True)
    b.add_argument("--output", required=True, help=".xlsx или .csv")
    b.add_argument("--column", help="столбец с наименованиями (если не найден автоматически)")
    b.add_argument("--sheet", help="лист Excel (по умолчанию «Расчет НМЦ» или первый)")
    b.add_argument("--no-rule", action="store_true")
    u = sub.add_parser("ui", help="веб-интерфейс Streamlit (http://localhost:8501)")
    u.add_argument("--port", type=int, default=8501)
    sub.add_parser("run-all", help="весь конвейер: prepare → tune → train → evaluate → parser-check → train --final → пример заявки → acceptance")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
        from . import pipeline as pl
        from .batch import cmd_batch
        if a.cmd == "prepare":
            pl.cmd_prepare(cfg)
        elif a.cmd == "tune":
            pl.cmd_tune(cfg)
        elif a.cmd == "train":
            pl.cmd_train(cfg, final=a.final)
        elif a.cmd == "evaluate":
            pl.cmd_evaluate(cfg)
        elif a.cmd == "parser-check":
            pl.cmd_parser_check(cfg)
        elif a.cmd == "acceptance":
            from .acceptance import run_acceptance
            run_acceptance(cfg)
        elif a.cmd == "predict":
            model = pl.load_model(cfg, final=not a.eval_model)
            pred = model.predict(a.text, rule_enabled=False if a.no_rule else None)
            _print_prediction(pred)
        elif a.cmd == "batch":
            model = pl.load_model(cfg, final=True)
            df, dt = cmd_batch(cfg, model, a.input, a.output, a.column, a.sheet, rule_enabled=False if a.no_rule else None)
            print(f"Обработано позиций: {len(df)} за {dt:.1f} с. Результат: {a.output}")
            print(df["Статус"].value_counts().to_string())
        elif a.cmd == "ui":
            import subprocess
            app = Path(__file__).resolve().parents[1] / "app.py"
            return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(a.port)])
        elif a.cmd == "run-all":
            t0 = time.time()
            pl.cmd_prepare(cfg)
            pl.cmd_tune(cfg)
            pl.cmd_train(cfg, final=False)
            pl.cmd_evaluate(cfg)
            pl.cmd_parser_check(cfg)
            pl.cmd_train(cfg, final=True)
            model = pl.load_model(cfg, final=True)
            out = rpath(cfg, cfg["paths"]["reports_dir"]) / "nmc_result.xlsx"
            df, dt = cmd_batch(cfg, model, rpath(cfg, cfg["paths"]["nmc_example"]), out)
            print(f"Пример заявки: {len(df)} позиций за {dt:.1f} с -> {out}")
            from .acceptance import run_acceptance
            run_acceptance(cfg)
            print(f"Готово за {time.time()-t0:.0f} с")
    except DataError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
