from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Чи буде дощ завтра?", page_icon="🌦️", layout="wide")

LABELS = {
    "MinTemp": "Мінімальна температура, °C",
    "MaxTemp": "Максимальна температура, °C",
    "Rainfall": "Опади за день, мм",
    "Evaporation": "Випаровування, мм",
    "Sunshine": "Сонячні години",
    "WindGustSpeed": "Швидкість поривів, км/год",
    "WindSpeed9am": "Швидкість вітру о 9:00, км/год",
    "WindSpeed3pm": "Швидкість вітру о 15:00, км/год",
    "Humidity9am": "Вологість о 9:00, %",
    "Humidity3pm": "Вологість о 15:00, %",
    "Pressure9am": "Тиск о 9:00, гПа",
    "Pressure3pm": "Тиск о 15:00, гПа",
    "Cloud9am": "Хмарність о 9:00 (октанти)",
    "Cloud3pm": "Хмарність о 15:00 (октанти)",
    "Temp9am": "Температура о 9:00, °C",
    "Temp3pm": "Температура о 15:00, °C",
    "Location": "Метеостанція",
    "WindGustDir": "Напрямок поривів",
    "WindDir9am": "Напрямок вітру о 9:00",
    "WindDir3pm": "Напрямок вітру о 15:00",
    "RainToday": "Чи був дощ сьогодні?",
}

IMAGES = Path(__file__).parent / "images"
MODELS = Path(__file__).parent / "models"

# назва групи -> (картинка, ознаки)
GROUPS = {
    "📍 Загальне": ("general.png", ["Location", "RainToday", "Rainfall", "Evaporation", "Sunshine"]),
    "🌡️ Температура": ("temperature.png", ["MinTemp", "MaxTemp", "Temp9am", "Temp3pm"]),
    "💨 Вітер": ("wind.png", ["WindGustDir", "WindGustSpeed", "WindDir9am", "WindSpeed9am",
                              "WindDir3pm", "WindSpeed3pm"]),
    "💧 Вологість, тиск, хмари": ("humidity.png", ["Humidity9am", "Humidity3pm", "Pressure9am",
                                                   "Pressure3pm", "Cloud9am", "Cloud3pm"]),
}


@st.cache_resource
def load_artifacts():
    return joblib.load(MODELS / "model.joblib")


def input_widget(col, artifacts):
    label = LABELS.get(col, col)
    if col in artifacts["categorical_cols"]:
        options = artifacts["categories"][col]
        return st.selectbox(label, options, index=None, placeholder="Невідомо")
    stats = artifacts["numeric_stats"][col]
    return st.number_input(
        label,
        min_value=float(stats["min"]),
        max_value=float(stats["max"]),
        value=float(stats["median"]),
        help="Очистіть поле, якщо значення невідоме.",
    )


def prepare_input(values, artifacts):
    """Формує таблицю з одним рядком. Порожні поля стають NaN,
    а імпутацію, масштабування та кодування виконує pipeline моделі."""
    row = {col: np.nan if values[col] is None else values[col]
           for col in artifacts["input_cols"]}
    df = pd.DataFrame([row])
    return df.astype({col: float for col in artifacts["numeric_cols"]})


artifacts = load_artifacts()
model = artifacts["model"]

st.title("🌦️ Чи буде дощ завтра?")
st.caption("Прогноз для метеостанцій Австралії на основі моделі Random Forest. "
           "Введіть сьогоднішні спостереження та натисніть кнопку.")

def render_group(title, image, cols, values):
    with st.container(border=True):
        st.subheader(title)
        if (IMAGES / image).exists():
            st.image(str(IMAGES / image), width="stretch")
        left, right = st.columns(2)
        for i, col in enumerate(cols):
            with left if i % 2 == 0 else right:
                values[col] = input_widget(col, artifacts)


with st.form("weather"):
    values = {}
    groups = list(GROUPS.items())
    for row in (groups[:2], groups[2:]):
        for column, (title, (image, cols)) in zip(st.columns(2), row):
            with column:
                render_group(title, image, cols, values)
    submitted = st.form_submit_button("Спрогнозувати", type="primary", width="stretch")

if submitted:
    X = prepare_input(values, artifacts)
    prediction = model.predict(X)[0]
    proba = dict(zip(model.classes_, model.predict_proba(X)[0]))
    rain = float(proba["Yes"])

    with st.container(border=True):
        if prediction == "Yes":
            st.subheader("🌧️ Yes: завтра очікується дощ")
        else:
            st.subheader("☀️ No: завтра дощу не очікується")
        left, right = st.columns(2)
        left.metric("Ймовірність прогнозу", f"{proba[prediction]:.1%}")
        right.metric("Ймовірність дощу", f"{rain:.1%}")
        st.progress(rain)
