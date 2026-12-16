"""Пакетный режим и режим одной строки (FR-08, FR-09, FR-10, FR-11)."""
from __future__ import annotations
import time
from pathlib import Path
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from .dataio import DataError, load_requests
from .textnorm import fmt_num

FILL = {"принять": "C6EFCE", "проверить": "FFEB9C", "ручная обработка": "FFC7CE"}


def explain(p) -> str:
    c = p.comps
    parts = [f"вид: {c.kind}" + (f" ({c.subkind})" if c.subkind else ""),
             f"D×t: {fmt_num(c.D)}×{fmt_num(c.t)}" if c.has_dims else "D×t: не найдено",
             f"класс: {c.klass or '—'}", f"группа: {c.group if c.group is not None else '—'}"]
    if c.letter:
        parts.append(f"группа прочности: {c.letter}")
    txt = "Распознано: " + "; ".join(parts) + "."
    if p.rules:
        txt += " Применено: " + "; ".join(p.rules) + "."
    if p.reasons:
        txt += " Замечания: " + "; ".join(p.reasons) + "."
    if p.analog:
        mism = [k for k, v in p.analog["match"].items() if not v]
        txt += (f" Ближайший по формулировке запрос из истории (сходство {p.analog['similarity']:.2f}): совпадение по всем компонентам."
                if not mism else
                f" Ближайший по формулировке запрос из истории (сходство {p.analog['similarity']:.2f}); отличается: " + ", ".join(mism) + ".")
    return txt


def result_frame(preds, req: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (_, r), p in zip(req.iterrows(), preds):
        cands = [c.text for c in p.candidates] + [""] * 3
        c = p.comps
        rows.append({
            "№": r["row"], "ID лота": r.get("lot", ""), "Поз. лота": r.get("position", ""),
            "Наименование (запрос)": r["request"], "Статус из заявки": r.get("input_status", ""),
            "Замена 1": cands[0], "Замена 2": cands[1], "Замена 3": cands[2],
            "Уверенность": round(p.confidence, 3), "Статус": p.status,
            "Вид": c.kind, "D": c.D, "t": c.t, "Класс К": c.klass or "", "Группа": c.group if c.group is not None else "",
            "Пояснение": explain(p)})
    df = pd.DataFrame(rows)
    # NFR-06: коммерческие данные не копируем; столбцы лота оставляем только если есть
    return df.drop(columns=[c for c in ("ID лота", "Поз. лота", "Статус из заявки") if (df[c] == "").all()])


def write_excel(df: pd.DataFrame, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    summ = df["Статус"].value_counts().rename_axis("Статус").reset_index(name="Позиций")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="Результат", index=False)
        summ.to_excel(xw, sheet_name="Сводка", index=False)
        pd.DataFrame(list(meta.items()), columns=["Параметр", "Значение"]).to_excel(xw, sheet_name="Параметры запуска", index=False)
        ws = xw.sheets["Результат"]
        widths = {"№": 5, "ID лота": 14, "Поз. лота": 9, "Наименование (запрос)": 55, "Статус из заявки": 24,
                  "Замена 1": 60, "Замена 2": 50, "Замена 3": 50, "Уверенность": 12, "Статус": 17, "Вид": 14, "D": 8, "t": 8,
                  "Класс К": 9, "Группа": 8, "Пояснение": 80}
        for i, col in enumerate(df.columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = widths.get(col, 12)
            ws.cell(row=1, column=i).font = Font(bold=True)
        st_col = list(df.columns).index("Статус") + 1
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            fill = FILL.get(row[st_col - 1].value)
            if fill:
                row[st_col - 1].fill = PatternFill("solid", fgColor=fill)
        ws.freeze_panes = "E2"
        ws.auto_filter.ref = ws.dimensions


def cmd_batch(cfg, model, input_path, output_path, column=None, sheet=None, rule_enabled=None):
    t0 = time.time()
    req = load_requests(input_path, cfg, column, sheet)
    if req.empty:
        raise DataError("В файле не найдено ни одной строки с наименованием МТР.")
    preds = model.predict_many(list(req.request), rule_enabled=rule_enabled)
    df = result_frame(preds, req)
    dt = time.time() - t0
    meta = {"Входной файл": Path(input_path).name, "Позиций": len(df), "Время обработки, с": round(dt, 2),
            "Версия модели": model.meta.get("version"), "Модель обучена на годах": str(model.meta.get("years")),
            "Правило э/с→б/ш": "включено" if (cfg["rule"]["enabled"] if rule_enabled is None else rule_enabled) else "выключено",
            "Граница, мм": cfg["rule"]["boundary_mm"], "Порог «принять» (tau)": model.tau,
            "Примечание": "Результат — предложение для проверки менеджером; окончательное решение за человеком."}
    out = Path(output_path)
    if out.suffix.lower() == ".csv":
        df.to_csv(out, index=False, encoding="utf-8-sig")
    else:
        write_excel(df, out, meta)
    return df, dt
