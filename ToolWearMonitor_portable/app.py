"""Операторский интерфейс ToolWear Monitor."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import engine as e

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="ToolWear Monitor", page_icon="⚙️", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: #f3f6fa;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMainBlockContainer"] {max-width: 1250px; padding: 2rem 2rem 3rem;}
h1 {color:#142942; font-size:2rem !important; letter-spacing:-.04em;}
h2,h3 {color:#142942; letter-spacing:-.025em;}
[data-testid="stMetric"] {
  background:white; border:1px solid #dce5ef; border-radius:14px;
  padding:18px 20px; box-shadow:0 3px 12px rgba(27,58,87,.04);
}
[data-testid="stMetricLabel"] {color:#52657a; font-weight:500;}
[data-testid="stMetricValue"] {color:#142942; font-weight:650;}
[data-testid="stVerticalBlockBorderWrapper"] {
  background:white; border-radius:14px; border-color:#dce5ef;
}
[data-testid="stAlert"] {border-radius:11px;}
[data-testid="stCaptionContainer"] {color:#52657a;}
</style>
""", unsafe_allow_html=True)

st.title("Контроль износа фрез")
st.caption("Оценка состояния инструмента и прогноз количества оставшихся проходов")

if not (ROOT / "models/config.json").exists():
    st.error("Отсутствуют сохранённые модели. Запустите сборку программы.")
    st.stop()


@st.cache_data(show_spinner=False)
def inputs():
    return e.config(), e.references()


@st.cache_data(show_spinner=False)
def load_example(tool):
    return e.example(tool)


def line_chart(plot, palette, ylabel, height=280, threshold=None):
    """Fixed color and units for every series, and a distinct threshold rule."""
    names = list(palette)
    first, last = int(plot.cut.iloc[0]), int(plot.cut.iloc[-1])
    x_domain = [first, last] if first != last else [first - .5, last + .5]
    data = plot.melt(id_vars="cut", var_name="series", value_name="value")
    layer = [{
        "mark": {"type": "line", "strokeWidth": 2.6, "clip": True,
                 "point": {"filled": True, "size": 20 if len(plot) > 100 else 44, "opacity": 0.9}},
        "encoding": {
            "x": {"field": "cut", "type": "quantitative", "title": "Проход",
                  "axis": {"tickMinStep": 1, "grid": False},
                  "scale": {"zero": False, "nice": False, "domain": x_domain}},
            "y": {"field": "value", "type": "quantitative", "title": ylabel,
                  "scale": {"zero": True, **({"domainMin": 0} if threshold is None else {})}},
            "color": {"field": "series", "type": "nominal", "title": None,
                      "scale": {"domain": names, "range": list(palette.values())},
                      "legend": {"orient": "top", "labelLimit": 160}},
            "tooltip": [{"field": "cut", "type": "quantitative", "title": "Проход",
                         "format": ".0f"},
                        {"field": "series", "type": "nominal", "title": "Показатель"},
                        {"field": "value", "type": "quantitative", "title": ylabel,
                         "format": ".1f"}]
        },
    }]
    if threshold is not None:
        layer.append({
            "data": {"values": [{"limit": float(threshold)}]},
            "mark": {"type": "rule", "color": "#c75b43", "strokeWidth": 1.8,
                     "strokeDash": [7, 5]},
            "encoding": {"y": {"field": "limit", "type": "quantitative"},
                         "tooltip": [{"field": "limit", "type": "quantitative",
                                      "title": "Предельный износ", "format": ".0f"}]}
        })
    spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "height": height,
        "layer": layer,
        "config": {
            "background": "transparent",
            "view": {"stroke": None},
            "axis": {"labelColor": "#53667a", "titleColor": "#53667a",
                     "domainColor": "#cbd5e1", "gridColor": "#e9eef4",
                     "tickColor": "#cbd5e1", "labelFontSize": 12,
                     "titleFontSize": 12, "titlePadding": 10},
            "legend": {"labelColor": "#334155", "labelFontSize": 12,
                       "symbolStrokeWidth": 3},
        },
    }
    st.vega_lite_chart(data, spec, use_container_width=True)


conf, refs = inputs()
threshold = float(conf["threshold"])
CUSTOM = "Загрузить свою фрезу"

with st.container(border=True):
    st.subheader("Инструмент")
    tool = st.selectbox("Выберите фрезу", [*e.TOOLS, CUSTOM],
                        format_func=lambda value: value if value == CUSTOM else f"Фреза {value.upper()}")
    if tool == CUSTOM:
        label = st.text_input("Название инструмента", value="Моя фреза", max_chars=80)
        files = st.file_uploader("Сигналы выполненных проходов", type=["csv"],
                                 accept_multiple_files=True,
                                 help="CSV без заголовков, 7 каналов PHM 2010 (50 кГц). Файлы должны идти от 001 до текущего прохода без пропусков.")
        st.caption("Загрузите файлы с первого по последний выполненный проход. Например: c_7_001.csv, c_7_002.csv.")
        file_key = tuple(sorted((f.name, f.size, getattr(f, "file_id", "")) for f in (files or [])))
        if st.button("Рассчитать состояние", type="primary", disabled=not files):
            st.session_state.pop("operator_custom", None)
            st.session_state.pop("operator_custom_key", None)
            try:
                with st.spinner("Обработка сигналов и расчёт прогноза…"):
                    result = e.infer(files, conf, device_name="cpu")
                    e.validate(result)
                    st.session_state.operator_custom = result
                    st.session_state.operator_custom_key = file_key
            except Exception as exc:
                st.error(f"Не удалось обработать сигналы: {exc}")
        raw = st.session_state.get("operator_custom")
        if raw is None or (files and st.session_state.get("operator_custom_key") != file_key):
            st.info("Добавьте CSV-файлы и нажмите «Рассчитать состояние».")
            st.stop()
        st.caption(f"Обработано проходов: {len(raw)}")
        tool_label = label.strip() or "Моя фреза"
        count_key = "pass_custom_" + hashlib.sha256(repr(st.session_state.get("operator_custom_key")).encode()).hexdigest()[:16]
    else:
        raw = load_example(tool)
        tool_label = f"Фреза {tool.upper()}"
        count_key = f"pass_{tool}"
        st.caption(f"Архивные данные · доступно {len(raw)} проходов")
    total = len(raw)
    if total > 1:
        n = st.slider("Сколько проходов уже выполнено", 1, total,
                      total if tool == CUSTOM else min(150, total), key=count_key)
    else:
        n = 1
        st.write("Выполнен 1 проход")
    marked = "y_true" in raw.columns and np.isfinite(raw["y_true"].to_numpy(float)).all()
    show_actual = st.checkbox("Показать фактический износ (разметка)",
                              value=False, key=f"actual_{tool}") if marked else False

# Reserve the result position before creating the model selector, so widget values
# are available for this run but the selection is visually below the charts.
results = st.container()
with st.container(border=True):
    st.subheader("Модель прогноза")
    model = st.radio(
        "Выберите модель",
        ["Hybrid Hysteresis", "SVR Final", "TCN Fusion"],
        horizontal=True,
        format_func=lambda name: {"Hybrid Hysteresis": "Гибрид (рекомендуемая)",
                                  "SVR Final": "SVR",
                                  "TCN Fusion": "TCN"}[name],
        label_visibility="collapsed",
        key="operator_model",
    )
    if model != "Hybrid Hysteresis":
        st.caption("Ресурс рассчитывается тем же алгоритмом, но точность прогнозирования ресурса для этой модели не подтверждена отдельно.")

with results:
    q = e.calculate(raw.iloc[:n].copy(), conf, refs, model=model)
    last = q.iloc[-1]
    wear = float(last["wear"])
    remaining = max(0.0, float(last["rul"]))
    reached = bool((q["wear"] >= threshold).any())

    st.subheader("Текущее состояние")
    a, b, c = st.columns(3)
    a.metric("Выполнено проходов", f"{n}")
    b.metric("Оценка износа", f"{wear:.1f} мкм")
    c.metric("Прогноз ресурса", f"{remaining:.0f} проходов")

    if reached:
        st.error("Предельный износ достигнут по прогнозу. Проверьте состояние инструмента.")
    elif remaining < 1:
        st.warning("Прогнозируемый ресурс менее одного прохода. Проверьте состояние инструмента.")
    else:
        st.info("Прогноз износа ниже предельного значения. Оценка не заменяет контроль состояния инструмента.")

    if show_actual:
        st.caption(f"Фактический износ на проходе {n}: {float(last['y_true']):.1f} мкм. "
                   "Размеченная фреза использовалась для обучения итоговой модели.")

    # Filter the display only after calculating using the entire observed prefix.
    graph_title, graph_control = st.columns([1.5, 1])
    with graph_title:
        st.subheader("Графики по проходам")
    with graph_control:
        # Keep the requested window independent of the current pass and model.
        # None means automatic full-history view; a number is a fixed window.
        requested_key = "operator_zoom_requested"
        input_key = "operator_zoom_input"

        def fix_zoom():
            value = st.session_state.get(input_key)
            st.session_state[requested_key] = max(1, int(value)) if value is not None else None

        def reset_zoom():
            st.session_state[requested_key] = None

        requested = st.session_state.get(requested_key)
        desired = n if requested is None else int(requested)
        if st.session_state.get(input_key) != desired:
            st.session_state[input_key] = desired
        st.number_input("Показать последние N проходов", min_value=1, step=1,
                        value=None, key=input_key, on_change=fix_zoom)
        st.button("Сбросить масштаб", key="operator_zoom_reset",
                  on_click=reset_zoom, use_container_width=True)
        shown = min(n, desired)
    visible = q.tail(int(shown))
    st.caption(f"Показаны проходы {int(visible.cut.iloc[0])}–{n} из {n} выполненных.")
    left, right = st.columns([1.5, 1])
    with left:
        with st.container(border=True):
            st.subheader("Износ инструмента")
            cols = ["cut", "wear"] + (["y_true"] if show_actual else [])
            plot = visible[cols].rename(columns={"wear": "Прогноз", "y_true": "Фактический износ"})
            palette = {"Прогноз": "#1769aa"}
            if show_actual:
                palette["Фактический износ"] = "#64748b"
            line_chart(plot, palette, "Износ, мкм", threshold=threshold)
            st.caption(f"Красный пунктир — предельный износ {threshold:g} мкм.")
    with right:
        with st.container(border=True):
            st.subheader("Остаточный ресурс")
            plot = visible[["cut", "rul"]].rename(columns={"rul": "Прогноз ресурса"})
            line_chart(plot, {"Прогноз ресурса": "#087f78"}, "Оставшиеся проходы")
            st.caption("Прогноз на основе выполненных проходов.")

    st.caption(f"{tool_label} · состояние на проходе {n}")
