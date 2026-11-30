from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


MODEL_PROGRESS = [
    {
        "stage": "TF-IDF + Logistic Regression",
        "week": 2,
        "accuracy": 0.8961,
        "precision_macro": 0.8902,
        "recall_macro": 0.8812,
        "f1_macro": 0.8844,
        "selection": "классический baseline",
    },
    {
        "stage": "Frozen RuBERT + Logistic Regression",
        "week": 2,
        "accuracy": 0.8571,
        "precision_macro": 0.8404,
        "recall_macro": 0.8735,
        "f1_macro": 0.8514,
        "selection": "предобученные признаки без fine-tuning",
    },
    {
        "stage": "Fine-tuned RuBERT, базовый запуск",
        "week": 3,
        "accuracy": 0.8571,
        "precision_macro": 0.8519,
        "recall_macro": 0.8580,
        "f1_macro": 0.8527,
        "selection": "лучшая эпоха по validation macro-F1",
    },
    {
        "stage": "Fine-tuned RuBERT, выбранная конфигурация",
        "week": 4,
        "accuracy": 0.8571,
        "precision_macro": 0.8566,
        "recall_macro": 0.8796,
        "f1_macro": 0.8666,
        "selection": "learning rate 5e-5, 100% train, 2 эпохи",
    },
]


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Не найден обязательный результат: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_week6_summary(project_root: Path) -> dict:
    """Собрать итоговую сводку, не запуская тяжёлое обучение повторно."""

    results = project_root / "results"
    week1 = _read_json(results / "rk2_week1" / "summary.json")
    week2 = _read_json(results / "rk2_week2" / "summary.json")
    week3 = _read_json(results / "rk2_week3" / "summary.json")
    week4 = _read_json(results / "rk2_week4" / "summary.json")
    week5 = _read_json(results / "rk2_week5" / "summary.json")

    return {
        "week": 6,
        "task": "Финальное объединение результатов РК2",
        "corpus": {
            "documents": 6,
            "articles_total": 325,
            "articles_for_classification": week2["article_count"],
            "train_articles": week2["train_count"],
            "test_articles": week2["test_count"],
        },
        "week1": {
            "selected_texts": week1["selected_text_count"],
            "tfidf_precision_at_2": week1["metrics"]["TF-IDF"]["precision_at_2"],
            "transformer_precision_at_2": week1["metrics"]["Transformer"]["precision_at_2"],
        },
        "model_progress": MODEL_PROGRESS,
        "selected_model": week4["selected_by_validation"],
        "interface": {
            "control_examples": week5["control_example_count"],
            "control_correct": week5["correct_count"],
            "ui_health": week5["ui_health_check"],
        },
        "methodological_notes": [
            "Классы получены из источника НПА, а не из ручной тематической разметки.",
            "Разбиение выполнено по статьям; статьи одного акта встречаются и в train, и в test.",
            "Пять UI-примеров являются функциональной проверкой, а не новой независимой оценкой.",
        ],
    }


def write_week6_results(project_root: Path, output_dir: Path) -> dict:
    summary = build_week6_summary(project_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "metric_progression.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=MODEL_PROGRESS[0].keys())
        writer.writeheader()
        writer.writerows(MODEL_PROGRESS)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Сводка шестой недели РК2")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path("results/rk2_week6"))
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    summary = write_week6_results(root, output)
    selected = summary["selected_model"]
    print(
        "Шестая неделя собрана: "
        f"выбранная модель macro-F1={selected['f1_macro']:.4f}; "
        f"файлы сохранены в {output}"
    )


if __name__ == "__main__":
    main()
