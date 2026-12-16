"""Проверка Streamlit-интерфейса без браузера (streamlit.testing)."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_starts_and_predicts():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4
    at.text_area[0].set_value("Труба электросварная 159х6 ГОСТ 10704-91 В-09Г2С-12 ГОСТ 10705-80").run()
    btn = [b for b in at.button if b.label == "Подобрать замену"][0]
    btn.click().run()
    assert not at.exception, at.exception
    txt = " ".join(c.value for c in at.code)
    assert "бесшовная 159х6" in txt
    assert any("ПРИНЯТЬ" in m.value or "ПРОВЕРИТЬ" in m.value for m in at.markdown)


def test_app_batch_demo():
    at = AppTest.from_file(APP, default_timeout=180).run()
    btn = [b for b in at.button if b.label == "Обработать заявку"][0]
    btn.click().run()
    assert not at.exception, at.exception
    assert "batch_df" in at.session_state and len(at.session_state["batch_df"]) >= 74
