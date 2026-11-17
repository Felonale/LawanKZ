"""Streamlit-интерфейс для классификации фрагментов НПА."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from lawankz.rk2_week2 import LABEL_NAMES
from lawankz.rk2_week5 import (
    MIN_INPUT_CHARACTERS,
    load_control_examples,
    load_model_bundle,
    predict_text,
)


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "results" / "rk2_week4" / "selected_model"
EXAMPLES_PATH = PROJECT_ROOT / "results" / "rk2_week5" / "control_examples.json"


st.set_page_config(
    page_title="LawanKZ — анализ НПА",
    page_icon=":material/balance:",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_resource(show_spinner=False)
def get_model_bundle() -> tuple[Any, Any]:
    """Один раз загрузить тяжёлую модель и повторно использовать её между запусками."""
    return load_model_bundle(MODEL_DIR)


def clear_result() -> None:
    """Убрать результат, который уже не соответствует тексту в поле ввода."""
    for key in ("last_result", "last_analyzed_text"):
        if key in st.session_state:
            del st.session_state[key]


def clear_input() -> None:
    """Очистить редактор и связанный с ним результат."""
    st.session_state.analysis_text = ""
    clear_result()


def result_as_json(result: dict[str, Any], analyzed_text: str) -> str:
    """Подготовить читаемый JSON-файл с исходным текстом и ответом модели."""
    return json.dumps(
        {"text": analyzed_text, "result": result},
        ensure_ascii=False,
        indent=2,
    )


def show_probabilities(probabilities: list[dict[str, Any]]) -> None:
    """Показать ранжирование классов штатными компонентами Streamlit."""
    st.markdown("#### Вероятности по всем классам")
    for item in probabilities:
        probability = float(item["probability"])
        st.progress(
            probability,
            text=f"**{item['label_ru']}** — {probability:.1%}",
        )

    with st.expander(
        "Точные значения",
        icon=":material/table_view:",
    ):
        probability_frame = pd.DataFrame(probabilities)[
            ["label_ru", "probability"]
        ].rename(columns={"label_ru": "Класс", "probability": "Вероятность"})
        probability_frame["Вероятность"] = probability_frame["Вероятность"].map(
            lambda value: f"{value:.2%}"
        )
        st.dataframe(
            probability_frame,
            hide_index=True,
            width="stretch",
            alt="Точные вероятности классов нормативных актов",
        )


def show_result(
    result: dict[str, Any],
    analyzed_text: str,
    expected_label: str | None = None,
) -> None:
    """Показать предсказание и коротко объяснить, насколько оно надёжно."""
    ranked = result["probabilities"]
    runner_up = ranked[1] if len(ranked) > 1 else None
    margin = (
        float(result["confidence"]) - float(runner_up["probability"])
        if runner_up
        else float(result["confidence"])
    )

    st.caption("Наиболее вероятный исходный документ")
    st.subheader(
        result["predicted_label_ru"],
        icon=":material/gavel:",
    )

    confidence_colors = {"высокая": "green", "средняя": "orange", "низкая": "red"}
    level = str(result["confidence_level"])
    st.badge(
        f"{level.capitalize()} уверенность",
        icon=":material/verified:" if level == "высокая" else ":material/info:",
        color=confidence_colors.get(level, "gray"),
    )

    metric_left, metric_middle, metric_right = st.columns(3)
    metric_left.metric(
        "Уверенность",
        f"{float(result['confidence']):.1%}",
        icon=":material/query_stats:",
        border=True,
    )
    metric_middle.metric(
        "Отрыв",
        f"{margin:.1%}",
        icon=":material/leaderboard:",
        border=True,
        help="Разница между первым и вторым местом. Чем больше отрыв, тем однозначнее выбор модели.",
    )
    metric_right.metric(
        "Фрагментов",
        int(result["chunk_count"]),
        icon=":material/segment:",
        border=True,
    )

    if level == "низкая":
        st.warning(
            "Несколько классов получили близкие оценки. Такой ответ лучше считать гипотезой, а не выводом.",
            icon=":material/warning:",
        )

    if expected_label:
        if result["predicted_label"] == expected_label:
            st.success(
                "Контрольный ответ совпал с известным источником статьи.",
                icon=":material/check_circle:",
            )
        else:
            st.warning(
                "Предсказание не совпало с источником статьи. Это полезный пример ошибки модели.",
                icon=":material/error:",
            )

    show_probabilities(ranked)
    st.download_button(
        "Скачать результат в JSON",
        data=result_as_json(result, analyzed_text),
        file_name="lawankz_analysis.json",
        mime="application/json",
        icon=":material/download:",
        width="stretch",
        on_click="ignore",
        key="download_result",
    )


examples = load_control_examples(EXAMPLES_PATH)
query_sample = st.query_params.get("sample", "1")
try:
    initial_index = min(max(int(query_sample) - 1, 0), max(len(examples) - 1, 0))
except ValueError:
    initial_index = 0

# Всё пользовательское состояние инициализируется в одном месте.
if "analysis_text" not in st.session_state:
    st.session_state.analysis_text = examples[initial_index]["text"] if examples else ""
if "control_choice" not in st.session_state:
    st.session_state.control_choice = initial_index


def update_example_text() -> None:
    """Подставить выбранный контрольный пример и сбросить старый результат."""
    if examples:
        st.session_state.analysis_text = examples[st.session_state.control_choice]["text"]
    clear_result()


model_ready = (MODEL_DIR / "model.safetensors").exists()

with st.sidebar:
    st.title("LawanKZ", icon=":material/balance:")
    st.caption("Учебный NLP-прототип для анализа нормативных правовых актов")
    st.badge(
        "Модель готова" if model_ready else "Модель не найдена",
        icon=":material/check_circle:" if model_ready else ":material/error:",
        color="green" if model_ready else "red",
    )

    with st.container(border=True):
        st.markdown("**Модель**")
        st.caption("Fine-tuned RuBERT · 6 классов · локальный запуск")

    with st.expander(
        "Поддерживаемые классы",
        icon=":material/category:",
    ):
        for label in LABEL_NAMES.values():
            st.markdown(f":material/description: {label}")

    st.caption(
        "Результат носит исследовательский характер и не является юридической консультацией."
    )


st.title("Анализ НПА", icon=":material/article:")
st.markdown(
    "Вставьте фрагмент закона или выберите контрольный пример. "
    "Модель оценит, из какого нормативного акта мог быть взят текст."
)
with st.container(horizontal=True, gap="xsmall"):
    st.badge("RuBERT", icon=":material/memory:", color="primary")
    st.badge("6 классов", icon=":material/category:", color="blue")
    st.badge("Локальная модель", icon=":material/lock:", color="gray")

st.space("small")
input_column, result_column = st.columns([1.05, 0.95], gap="large")

with input_column.container(border=True, height="stretch"):
    st.subheader("Исходный текст", icon=":material/edit_note:")
    if examples:
        st.selectbox(
            "Контрольный пример",
            options=range(len(examples)),
            format_func=lambda index: (
                f"Тест {examples[index]['sample_id']} · {examples[index]['expected_label_ru']}"
            ),
            key="control_choice",
            on_change=update_example_text,
            help="Примеры взяты из test-выборки и не участвовали в обучении.",
        )

    text = st.text_area(
        "Текст статьи или фрагмента",
        key="analysis_text",
        height=330,
        placeholder="Например: оператор обязан обеспечить защиту персональных данных…",
        on_change=clear_result,
    )
    normalized_text = " ".join(text.split())
    word_count = len(normalized_text.split()) if normalized_text else 0
    input_ready = len(normalized_text) >= MIN_INPUT_CHARACTERS
    st.caption(
        f"{word_count} слов · {len(normalized_text)} символов. "
        "Длинный текст автоматически делится на фрагменты."
    )
    if text and not input_ready:
        st.caption(f"Для анализа нужно не менее {MIN_INPUT_CHARACTERS} символов.")

    analyze_column, clear_column = st.columns([3, 1])
    analyze_clicked = analyze_column.button(
        "Анализировать",
        type="primary",
        width="stretch",
        icon=":material/search_insights:",
        disabled=not input_ready or not model_ready,
        shortcut="Mod+Enter",
        key="analyze_text",
    )
    clear_column.button(
        "Очистить",
        width="stretch",
        icon=":material/ink_eraser:",
        on_click=clear_input,
        disabled=not bool(text),
        key="clear_text",
    )

autorun = st.query_params.get("autorun", "0") == "1"
should_run = analyze_clicked or (
    autorun and input_ready and model_ready and not st.session_state.get("autorun_done", False)
)

with result_column.container(border=True, height="stretch"):
    st.subheader("Результат анализа", icon=":material/analytics:")
    if should_run:
        try:
            with st.spinner("RuBERT читает текст и сравнивает шесть классов…"):
                tokenizer, model = get_model_bundle()
                result = predict_text(text, tokenizer, model)
            st.session_state.last_result = result
            st.session_state.last_analyzed_text = text
            st.session_state.autorun_done = True
        except (ValueError, FileNotFoundError) as error:
            st.error(str(error), icon=":material/block:")

    result_is_current = (
        "last_result" in st.session_state
        and st.session_state.get("last_analyzed_text") == text
    )
    if result_is_current:
        expected = None
        if examples:
            selected_example = examples[st.session_state.control_choice]
            if text == selected_example["text"]:
                expected = selected_example["expected_label"]
        show_result(st.session_state.last_result, text, expected)
    else:
        st.info(
            "Введите текст и нажмите «Анализировать». Здесь появятся предполагаемый документ, уверенность и сравнение всех классов.",
            icon=":material/touch_app:",
        )
        with st.container(border=True):
            st.markdown("**Как читать будущий результат**")
            st.markdown(
                "- **Уверенность** — доля вероятности победившего класса.\n"
                "- **Отрыв** — разница между первым и вторым местом.\n"
                "- Чем оба числа выше, тем однозначнее ответ модели."
            )


with st.expander(
    "Как модель получает ответ",
    icon=":material/schema:",
):
    st.markdown(
        """
1. Текст делится на фрагменты, чтобы поместиться в ограничение BERT.
2. Токенизатор превращает слова и части слов в числовые идентификаторы.
3. Fine-tuned RuBERT выдаёт оценку для каждого из шести классов.
4. Для длинного текста оценки фрагментов усредняются.
5. Softmax превращает оценки в вероятности, сумма которых равна 100%.

Низкая уверенность или маленький отрыв означают, что несколько документов используют похожую лексику.
"""
    )
