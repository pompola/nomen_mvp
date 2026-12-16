"""AC-10, AC-11 и поведение статусов."""
import pandas as pd
from nomenmatch.pipeline import load_model
from nomenmatch.batch import cmd_batch
from nomenmatch.dataio import rpath


def test_slide_example(cfg):
    m = load_model(cfg, final=False)
    p = m.predict("Труба электросварная 159х6 ГОСТ 10704-91 В-09Г2С-12 ГОСТ 10705-80")
    txt = " | ".join(p.top_texts())
    assert "бесшовная 159х6" in p.candidates[0].text and "820х10" not in txt


def test_rule_can_be_switched_off(cfg):
    m = load_model(cfg, final=False)
    on = m.predict("Труба электросварная группа 2 219х8 К52 ТТТ-01.02.04-01", rule_enabled=True)
    off = m.predict("Труба электросварная группа 2 219х8 К52 ТТТ-01.02.04-01", rule_enabled=False)
    assert on.candidates[0].kind == "бесшовная" and on.rules
    assert not off.rules


def test_unknown_goes_to_manual(cfg):
    m = load_model(cfg, final=True)
    p = m.predict("Труба бурильная УБТ, OD 121/ID 51х35 мм, ст.4145HM")
    assert p.status == "ручная обработка"
    p2 = m.predict("что-то непонятное без размеров")
    assert p2.status == "ручная обработка"


def test_batch_nmc(cfg, tmp_path):
    m = load_model(cfg, final=True)
    out = tmp_path / "r.xlsx"
    df, dt = cmd_batch(cfg, m, rpath(cfg, cfg["paths"]["nmc_example"]), out)
    assert len(df) >= 74 and out.exists()
    assert set(df["Статус"]) <= {"принять", "проверить", "ручная обработка"}
    assert "Грузополучатель" not in df.columns        # NFR-06
    drill = df[df["Наименование (запрос)"].str.contains("бурильн", case=False)]
    assert len(drill) == 2 and (drill["Статус"] == "ручная обработка").all()


def test_csv_input(cfg, tmp_path):
    f = tmp_path / "in.csv"
    pd.DataFrame({"Наименование": ["Труба бесшовная группа 4 219х8 К52 ТТТ-01.02.04-01"]}).to_csv(f, index=False)
    m = load_model(cfg, final=True)
    df, _ = cmd_batch(cfg, m, f, tmp_path / "o.csv")
    assert len(df) == 1 and df["Замена 1"].iloc[0].startswith("Труба бесшовная")
