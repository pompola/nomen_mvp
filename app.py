"""Streamlit-интерфейс MVP «Подбор замен номенклатуры труб».

Запуск:  streamlit run app.py      (или: python -m nomenmatch ui)
"""
from __future__ import annotations
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from nomenmatch import __version__                                   # noqa: E402
from nomenmatch import pipeline as pl                                # noqa: E402
from nomenmatch.batch import explain, result_frame, write_excel      # noqa: E402
from nomenmatch.dataio import DataError, load_config, load_requests, rpath   # noqa: E402
from nomenmatch.textnorm import fmt_num                              # noqa: E402

st.set_page_config(page_title="Подбор замен номенклатуры", page_icon="🔩", layout="wide")

STATUS_STYLE = {"принять": ("#C6EFCE", "#1E6B33"), "проверить": ("#FFEB9C", "#7A5B00"),
                "ручная обработка": ("#FFC7CE", "#9C0006")}
EXAMPLES = [
    "Труба электросварная 159х6 ГОСТ 10704-91 В-09Г2С-12 ГОСТ 10705-80",
    "Труба электросварная группа 2 219х8 К52 с наружным покрытием усиленного типа конструкция №1 ТТТ-01.02.04-01",
    "Труба бесшовная группа 4 219х8 К52 ТТТ-01.02.04-01",
    "Труба обсадная ОТТГ-146х7,7-Е ГОСТ 632-80 А или эквивалент",
    "Труба НКТ 73x5,5-К ГОСТ 633-80 А или эквивалент",
    "Труба бурильная УБТ, OD 121/ID 51х35 мм, ст.4145HM",
]


@st.cache_resource(show_spinner="Загрузка конфигурации…")
def get_cfg():
    return load_config(str(ROOT / "config.yaml"))


@st.cache_resource(show_spinner="Загрузка модели…")
def get_model(final: bool):
    return pl.load_model(get_cfg(), final=final)


def badge(status: str) -> str:
    bg, fg = STATUS_STYLE.get(status, ("#eee", "#333"))
    return (f"<span style='background:{bg};color:{fg};padding:4px 14px;border-radius:14px;"
            f"font-weight:600'>{status.upper()}</span>")


def style_status(df: pd.DataFrame):
    def color(v):
        bg, fg = STATUS_STYLE.get(v, ("", ""))
        return f"background-color:{bg};color:{fg};font-weight:600" if bg else ""
    return df.style.map(color, subset=["Статус"])


def show_prediction(p):
    c = p.comps
    left, right = st.columns([3, 1])
    with left:
        st.markdown(badge(p.status), unsafe_allow_html=True)
    with right:
        st.metric("Уверенность", f"{p.confidence:.2f}")
    st.progress(min(max(p.confidence, 0.0), 1.0))

    st.subheader("Распознано в запросе")
    cols = st.columns(5)
    cols[0].metric("Вид изделия", c.kind + (f" ({c.subkind})" if c.subkind else ""))
    cols[1].metric("D × t, мм", f"{fmt_num(c.D)} × {fmt_num(c.t)}" if c.has_dims else "не найдено")
    cols[2].metric("Класс К", c.klass or "нет")
    cols[3].metric("Группа", str(c.group) if c.group is not None else "нет")
    cols[4].metric("Буква прочности", c.letter or "нет")
    extra = []
    if c.ttt:
        extra.append(f"ТТТ: {c.ttt.upper()}")
    if c.standards:
        extra.append("стандарты: " + ", ".join(sorted(s.upper() for s in c.standards)))
    for flag, name in [(c.outer_coating, "наружное покрытие"), (c.inner_coating, "внутреннее покрытие"),
                       (c.impact, "ударная вязкость"), (c.equiv, "«или эквивалент»"), (c.questionnaire, "опросный лист")]:
        if flag:
            extra.append(name)
    if extra:
        st.caption(" • ".join(extra))

    st.subheader("Варианты замены")
    if not p.candidates:
        st.error("Замена не сформирована. Позицию нужно обработать вручную.")
    for i, cand in enumerate(p.candidates, 1):
        with st.container(border=True):
            st.markdown(f"**Вариант {i}**  ·  вероятность шаблона {cand.prob:.2f}")
            st.code(cand.text, language=None, wrap_lines=True)
            if cand.missing:
                st.warning("В шаблоне нет значений: " + ", ".join(cand.missing))
    if p.rules:
        st.info("Применено: " + "; ".join(p.rules))
    for r in p.reasons:
        st.warning(r)
    if p.analog:
        a = p.analog
        with st.expander(f"Ближайший по формулировке запрос из истории (сходство {a['similarity']:.2f})"):
            st.write("**Запрос:**", a["request"])
            st.write("**Его замена:**", a["replacement"])
            st.dataframe(pd.DataFrame({"Компонент": list(a["match"].keys()),
                                       "Совпадает": ["✓" if v else "✗" for v in a["match"].values()]}),
                         hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ боковая панель
cfg = get_cfg()
with st.sidebar:
    st.title("🔩 Подбор замен")
    st.caption(f"MVP v{__version__} · учебный проект")
    model_files = {"Итоговая (обучена на 2022 + 2023)": True, "Оценочная (только 2022)": False}
    choice = st.radio("Модель", list(model_files), index=0)
    final = model_files[choice]
    rule_on = st.toggle("Правило «электросварная < 530 мм → бесшовная»", value=bool(cfg["rule"]["enabled"]),
                        help="Граница и сила правила задаются в config.yaml (rule.*).")
    model_ok = True
    try:
        model = get_model(final)
    except DataError as e:
        model_ok, model = False, None
        st.error(str(e))
    if model_ok:
        tau_default = float(cfg["thresholds"]["tau"]) if cfg["thresholds"].get("tau") is not None else float(model.tau or 0.6)
        tau = st.slider("Порог уверенности для «принять»", 0.0, 1.0, round(tau_default, 2), 0.01,
                        help="Выше порога — статус «принять», ниже — «проверить».")
        st.caption(f"Модель обучена на годах: {model.meta.get('years')}; пар: {model.meta.get('n_pairs')}; "
                   f"шаблонов замены: {len(model.templates)}.")
    st.divider()
    st.caption("Результат — предложение для проверки менеджером. Окончательное решение остаётся за человеком.")

if not model_ok:
    st.title("Подбор замен номенклатуры")
    st.warning("Обученная модель не найдена. Её можно создать здесь (около 2–3 минут) или командой "
               "`python -m nomenmatch run-all`.")
    if st.button("Обучить модель сейчас", type="primary"):
        with st.spinner("Подготовка данных, подбор параметров, обучение…"):
            try:
                pl.cmd_prepare(cfg)
                pl.cmd_tune(cfg)
                pl.cmd_train(cfg, final=False)
                pl.cmd_train(cfg, final=True)
                get_model.clear()
                st.success("Готово. Обновите страницу.")
                st.rerun()
            except DataError as e:
                st.error(str(e))
    st.stop()

st.title("Подбор замен номенклатуры труб по запросу клиента")
tab1, tab2, tab3, tab4 = st.tabs(["Одна позиция", "Заявка (Excel / CSV)", "Качество модели", "О системе"])

# ------------------------------------------------------------------ одна позиция
with tab1:
    st.write("Введите наименование МТР из запроса клиента. Система разберёт его на компоненты и предложит до трёх замен.")
    ex = st.selectbox("Пример запроса", ["(ввести своё)"] + EXAMPLES)
    default = "" if ex == "(ввести своё)" else ex
    text = st.text_area("Наименование МТР", value=default, height=110, key=f"req_{ex}",
                        placeholder="Труба электросварная группа 2 219х8 К52 ТТТ-01.02.04-01")
    if st.button("Подобрать замену", type="primary", disabled=not text.strip()):
        pred = model.predict(text.strip(), rule_enabled=rule_on, tau=tau)
        show_prediction(pred)

# ------------------------------------------------------------------ заявка
with tab2:
    st.write("Загрузите заявку: Excel (в том числе лист «Расчет НМЦ») или CSV со столбцом наименований.")
    up = st.file_uploader("Файл заявки", type=["xlsx", "xlsm", "csv"])
    use_demo = st.checkbox("Использовать образец заявки из архива (лист «Расчет НМЦ»)", value=up is None)
    sheet = column = None
    path = None
    if up is not None:
        suffix = Path(up.name).suffix
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(up.getbuffer())
        tmp.close()
        path = tmp.name
        if suffix.lower() in (".xlsx", ".xlsm"):
            sheets = pd.ExcelFile(path).sheet_names
            default_sheet = cfg["sheet_request"] if cfg["sheet_request"] in sheets else sheets[0]
            sheet = st.selectbox("Лист", sheets, index=sheets.index(default_sheet))
    elif use_demo:
        path = str(rpath(cfg, cfg["paths"]["nmc_example"]))
        st.caption(f"Образец: {Path(path).name}, лист «{cfg['sheet_request']}»")
    if path:
        req = None
        try:
            req = load_requests(path, cfg, column, sheet)
        except DataError as e:
            st.warning(str(e))
            try:
                raw = pd.read_csv(path, sep=None, engine="python") if path.endswith(".csv") else pd.read_excel(path, sheet_name=sheet)
                column = st.selectbox("Столбец с наименованиями", list(map(str, raw.columns)))
                req = pd.DataFrame({"row": range(1, len(raw) + 1), "request": raw[column].astype(str)})
                req = req[raw[column].notna().values].reset_index(drop=True)
            except Exception as e2:   # noqa: BLE001
                st.error(f"Не удалось прочитать файл: {e2}")
        if req is not None and len(req):
            st.write(f"Найдено позиций: **{len(req)}**")
            if st.button("Обработать заявку", type="primary"):
                with st.spinner("Подбор замен…"):
                    preds = model.predict_many(list(req.request), rule_enabled=rule_on, tau=tau)
                    df = result_frame(preds, req)
                st.session_state["batch_df"], st.session_state["batch_preds"] = df, preds
    if "batch_df" in st.session_state:
        df = st.session_state["batch_df"]
        counts = df["Статус"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Позиций", len(df))
        for col, s in zip((c2, c3, c4), ("принять", "проверить", "ручная обработка")):
            col.metric(s.capitalize(), int(counts.get(s, 0)))
        flt = st.multiselect("Показать статусы", list(STATUS_STYLE), default=list(STATUS_STYLE))
        show = df[df["Статус"].isin(flt)]
        st.dataframe(style_status(show), use_container_width=True, hide_index=True, height=420)
        idx = st.number_input("Подробности по позиции №", 1, len(df), 1)
        with st.expander("Пояснение и компоненты выбранной позиции", expanded=False):
            show_prediction(st.session_state["batch_preds"][int(idx) - 1])
        d1, d2 = st.columns(2)
        with tempfile.TemporaryDirectory() as td:
            xp = Path(td) / "результат.xlsx"
            write_excel(df, xp, {"Версия модели": model.meta.get("version"), "Правило э/с→б/ш": "включено" if rule_on else "выключено",
                                 "Порог принять (tau)": tau, "Позиций": len(df)})
            d1.download_button("Скачать Excel", xp.read_bytes(), "результат_замен.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        d2.download_button("Скачать CSV", df.to_csv(index=False).encode("utf-8-sig"), "результат_замен.csv", "text/csv")

# ------------------------------------------------------------------ качество
with tab3:
    rep = rpath(cfg, cfg["paths"]["reports_dir"])
    st.write("Результаты оценки: обучение на 2022 г., тест на 2023 г. (330 пар). Файлы создаются командой `python -m nomenmatch run-all`.")
    f = rep / "metrics_summary.csv"
    if f.exists():
        st.subheader("Целевые метрики M1–M5")
        st.dataframe(pd.read_csv(f, encoding="utf-8-sig"), hide_index=True, use_container_width=True)
        fig = rep / "fig_key_accuracy.png"
        if fig.exists():
            st.image(str(fig), caption="M1: ключевые параметры (вид + D×t + класс), Top-1")
        w = rep / "metrics_wide.csv"
        if w.exists():
            with st.expander("Полная таблица по подвыборкам и листам (M7)"):
                st.dataframe(pd.read_csv(w, encoding="utf-8-sig"), hide_index=True, use_container_width=True)
        a = rep / "acceptance.csv"
        if a.exists():
            with st.expander("Автопроверка критериев приёмки"):
                st.dataframe(pd.read_csv(a, encoding="utf-8-sig"), hide_index=True, use_container_width=True)
        e = rep / "errors.csv"
        if e.exists():
            with st.expander("Ошибки на тесте"):
                st.dataframe(pd.read_csv(e, encoding="utf-8-sig"), hide_index=True, use_container_width=True)
    else:
        st.info("Отчёты ещё не созданы. Выполните `python -m nomenmatch run-all`.")
    q = rpath(cfg, cfg["paths"]["processed_dir"]) / "quality_report.md"
    if q.exists():
        with st.expander("Отчёт о качестве данных"):
            st.markdown(q.read_text(encoding="utf-8"))

# ------------------------------------------------------------------ о системе
with tab4:
    st.markdown("""
**Что делает система.** Разбирает наименование МТР из запроса клиента на компоненты (вид трубы, группа, диаметр × толщина,
класс прочности, покрытие, нормативные документы), подбирает шаблон замены по истории 2022–2023 гг. и подставляет параметры запроса.

**Статусы.**
* **принять**: высокая уверенность, вид и размеры распознаны. Быстро проверьте глазами.
* **проверить**: нетипичный размер, не указан класс или незнакомая формулировка. Сверьте с распознанными компонентами.
* **ручная обработка**: вид изделия не распознан, нет размеров или запрос не похож на историю (бурильные трубы, опросные листы).

**Ограничения.** Данных немного (762 пары, в основном диаметры до 530 мм). Стандарты замены меняются от года к году,
актуальный перечень ТУ у заказчика не получен (его можно задать в `config.yaml`, раздел `standards_substitutions`).
Возможности заводов, наличие и сроки не учитываются. Коммерческие данные заявки (грузополучатели, количества, коды МТР)
в результат не копируются.
""")
