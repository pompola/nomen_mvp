"""Чтение, очистка и разбиение данных (FR-01, FR-05, п. 4.3–4.5)."""
from __future__ import annotations
import re
from pathlib import Path
import pandas as pd
from .textnorm import norm_key, normalize
from .variants import split_variants


class DataError(Exception):
    """Понятное пользователю сообщение об ошибке данных (NFR-08)."""


def load_config(path: str | Path = "config.yaml") -> dict:
    import yaml
    p = Path(path)
    if not p.exists():
        raise DataError(f"Не найден конфигурационный файл: {p}. Запускайте команды из корня проекта.")
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(p.resolve().parent)
    return cfg


def rpath(cfg: dict, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def load_raw_pairs(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Читает листы «НГП» и «ОБС, НКТ» всех файлов; возвращает сырые строки и счётчики."""
    rows, stats = [], {"raw_rows": 0, "per_sheet": {}}
    raw_dir = rpath(cfg, cfg["paths"]["raw_dir"])
    for f in cfg["files"]:
        fp = raw_dir / f["name"]
        if not fp.exists():
            raise DataError(f"Не найден файл данных: {fp}. Положите файлы архива в {raw_dir}.")
        for sh in cfg["sheets_pairs"]:
            try:
                df = pd.read_excel(fp, sheet_name=sh)
            except ValueError:
                raise DataError(f"В файле {fp.name} нет листа «{sh}».")
            if df.shape[1] < 2:
                raise DataError(f"На листе «{sh}» файла {fp.name} ожидалось 2 столбца (запрос, замена).")
            df = df.iloc[:, :2]
            df.columns = ["src", "tgt"]
            df["year"], df["sheet"] = f["year"], sh
            df["file_row"] = range(2, len(df) + 2)       # номер строки в Excel
            stats["per_sheet"][f"{f['year']}|{sh}"] = len(df)
            stats["raw_rows"] += len(df)
            rows.append(df)
    return pd.concat(rows, ignore_index=True), stats


def clean_pairs(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Удаляет пустые строки и строки без замены; дедупликация в пределах года."""
    q = {"raw_rows": len(raw)}
    empty_both = raw.src.isna() & raw.tgt.isna()
    no_tgt = raw.src.notna() & raw.tgt.isna()
    no_src = raw.src.isna() & raw.tgt.notna()
    q["empty_rows"] = int(empty_both.sum())
    q["no_replacement_rows"] = int(no_tgt.sum())
    q["no_request_rows"] = int(no_src.sum())
    df = raw.dropna(subset=["src", "tgt"]).copy()
    df["src"], df["tgt"] = df.src.astype(str), df.tgt.astype(str)
    df["row_id"] = df.year.astype(str) + "|" + df.sheet + "|" + df.file_row.astype(str)
    q["clean_rows"] = len(df)
    df["src_key"], df["tgt_key"] = df.src.map(norm_key), df.tgt.map(norm_key)
    df["freq"] = df.groupby(["year", "src_key", "tgt_key"]).row_id.transform("size")
    uniq = df.drop_duplicates(["year", "src_key", "tgt_key"]).copy()
    q["unique_pairs"] = len(uniq)
    q["unique_pairs_by_year"] = {int(y): int(n) for y, n in uniq.groupby("year").size().items()}
    q["unique_requests_raw"] = int(df.src.nunique())
    q["multi_variant_rows"] = int(df.tgt.str.contains(r"\sили\s|\n").sum())
    q["glued_variant_cells"] = int(df.tgt.str.contains(r"[0-9\)\]А-Яа-я\.]Труб[аы]").sum())
    q["tgt_trailing_spaces"] = int((df.tgt != df.tgt.str.strip()).sum())
    q["tgt_equals_src"] = int((df.src.str.strip() == df.tgt.str.strip()).sum())
    q["has_ttt_share"] = float(df.src.str.contains("ТТТ").mean())
    q["variants_total_rows"] = len(df)
    return uniq.reset_index(drop=True), q


def split_train_test(pairs: pd.DataFrame, cfg: dict):
    """Хронологическое разбиение (п. 4.4): обучение — train_year, тест — test_year."""
    ty, ey = cfg["split"]["train_year"], cfg["split"]["test_year"]
    train = pairs[pairs.year == ty].reset_index(drop=True)
    test = pairs[pairs.year == ey].reset_index(drop=True)
    seen = test.src_key.isin(set(train.src_key)).values
    return train, test, seen


def find_request_column(df: pd.DataFrame, cfg: dict, column: str | None = None) -> str:
    if column:
        if column not in df.columns:
            raise DataError(f"В файле нет столбца «{column}». Доступные столбцы: {list(map(str, df.columns))}")
        return column
    for cand in cfg["batch"]["request_column_candidates"]:
        for c in df.columns:
            if str(c).strip().lower() == cand.lower():
                return c
    raise DataError("Не найден столбец с наименованием МТР. Укажите его явно: --column \"Название столбца\". "
                    f"Ищем: {cfg['batch']['request_column_candidates']}")


def load_requests(path: str | Path, cfg: dict, column: str | None = None, sheet: str | None = None) -> pd.DataFrame:
    """Читает заявку: CSV/Excel с произвольной таблицей либо лист «Расчет НМЦ» (формат лотов)."""
    p = Path(path)
    if not p.exists():
        raise DataError(f"Файл не найден: {p}")
    suffix = p.suffix.lower()
    if suffix in (".csv", ".txt"):
        try:
            df = pd.read_csv(p, sep=None, engine="python", encoding="utf-8-sig")
        except Exception:                       # один столбец / нестандартный разделитель
            df = pd.read_csv(p, sep=";", encoding="utf-8-sig")
        col = find_request_column(df, cfg, column)
        out = pd.DataFrame({"row": range(1, len(df) + 1), "request": df[col].astype(str)})
        return out[df[col].notna().values].reset_index(drop=True)
    if suffix not in (".xlsx", ".xlsm", ".xls"):
        raise DataError(f"Неподдерживаемый формат файла: {suffix}. Используйте .xlsx или .csv")
    xl = pd.ExcelFile(p)
    sh = sheet or (cfg["sheet_request"] if cfg["sheet_request"] in xl.sheet_names else xl.sheet_names[0])
    if sh not in xl.sheet_names:
        raise DataError(f"В файле нет листа «{sh}». Доступные листы: {xl.sheet_names}")
    raw = pd.read_excel(p, sheet_name=sh, header=None)
    # ищем строку заголовков
    hdr = None
    for i in range(min(10, len(raw))):
        vals = [str(v).strip() for v in raw.iloc[i].tolist()]
        if column and column in vals or any(c.lower() in [v.lower() for v in vals] for c in cfg["batch"]["request_column_candidates"]):
            hdr = i
            break
    if hdr is None:
        raise DataError(f"На листе «{sh}» не найден заголовок со столбцом наименований. Укажите --column.")
    df = raw.iloc[hdr + 1:].copy()
    df.columns = [str(v).strip() for v in raw.iloc[hdr].tolist()]
    col = find_request_column(df, cfg, column)
    status_col = next((c for c in df.columns for cand in cfg["batch"]["status_column_candidates"]
                       if str(c).strip().lower() == cand.lower()), None)
    df = df[df[col].notna()].reset_index(drop=True)
    out = pd.DataFrame({"row": range(1, len(df) + 1), "request": df[col].astype(str)})
    if "ID лота" in df.columns:
        out["lot"] = df["ID лота"].values
    if "Поз. лота" in df.columns:
        out["position"] = df["Поз. лота"].values
    if status_col is not None:
        out["input_status"] = df[status_col].values
    return out
