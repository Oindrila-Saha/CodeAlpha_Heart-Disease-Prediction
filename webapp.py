from __future__ import annotations

import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_disease_model_expanded.joblib"
DATA_PATH = BASE_DIR / "heart_cleaned_920.csv"
METRICS_PATH = BASE_DIR / "expanded_model_comparison.csv"

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
]

INTEGER_FEATURES = {"age", "sex", "cp", "fbs", "restecg", "exang", "slope"}
CATEGORICAL_OPTIONS = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
}
VALUE_LIMITS = {
    "age": (1, 120),
    "trestbps": (50, 300),
    "chol": (50, 700),
    "thalach": (40, 250),
    "oldpeak": (-5, 15),
}
REQUIRED_METRICS = {"Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"}


def load_resources():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dashboard dataset not found: {DATA_PATH}")
    if not METRICS_PATH.is_file():
        raise FileNotFoundError(f"Model comparison file not found: {METRICS_PATH}")

    model = joblib.load(MODEL_PATH)
    if list(getattr(model, "feature_names_in_", [])) != FEATURES:
        raise ValueError(
            "The expanded model input features do not match the expected 11-feature schema."
        )

    dataset = pd.read_csv(DATA_PATH)
    required_dataset_columns = set(FEATURES) | {"target", "dataset_source"}
    missing_columns = required_dataset_columns.difference(dataset.columns)
    if missing_columns:
        raise ValueError(
            f"The dashboard dataset is missing columns: {', '.join(sorted(missing_columns))}"
        )

    metrics = pd.read_csv(METRICS_PATH)
    missing_metrics = REQUIRED_METRICS.difference(metrics.columns)
    if missing_metrics:
        raise ValueError(
            f"The model comparison file is missing columns: {', '.join(sorted(missing_metrics))}"
        )
    return model, dataset, metrics


def build_dashboard_data(
    dataset: pd.DataFrame, metrics: pd.DataFrame, model
) -> dict:
    target_counts = dataset["target"].value_counts().reindex([0, 1], fill_value=0)
    age_groups = pd.cut(
        dataset["age"],
        bins=[0, 39, 49, 59, 69, 120],
        labels=["Under 40", "40-49", "50-59", "60-69", "70+"],
        include_lowest=True,
    )
    age_distribution = (
        dataset.assign(age_group=age_groups)
        .groupby(["age_group", "target"], observed=False)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[0, 1], fill_value=0)
    )
    chest_pain_counts = (
        dataset["cp"].value_counts().reindex([1, 2, 3, 4], fill_value=0)
    )
    source_counts = dataset["dataset_source"].value_counts()

    model_metrics = []
    for row in metrics.to_dict(orient="records"):
        model_metrics.append(
            {
                "model": str(row["Model"]),
                "accuracy": float(row["Accuracy"]),
                "precision": float(row["Precision"]),
                "recall": float(row["Recall"]),
                "f1": float(row["F1 Score"]),
                "roc_auc": float(row["ROC AUC"]),
            }
        )

    classifier_name = type(model.named_steps["classifier"]).__name__
    display_names = {
        "LogisticRegression": "Logistic Regression",
        "RandomForestClassifier": "Random Forest",
        "HistGradientBoostingClassifier": "Hist. Gradient Boosting",
    }

    return {
        "records": int(len(dataset)),
        "mean_age": round(float(dataset["age"].mean()), 1),
        "median_age": round(float(dataset["age"].median()), 1),
        "target_counts": [int(target_counts.loc[0]), int(target_counts.loc[1])],
        "target_percentages": [
            round(float(target_counts.loc[label] / len(dataset) * 100), 1)
            for label in (0, 1)
        ],
        "age_groups": {
            "labels": [str(label) for label in age_distribution.index],
            "class_0": [int(value) for value in age_distribution[0].tolist()],
            "class_1": [int(value) for value in age_distribution[1].tolist()],
        },
        "chest_pain": {
            "labels": [f"Type {value}" for value in chest_pain_counts.index],
            "counts": [int(value) for value in chest_pain_counts.tolist()],
        },
        "sources": {
            "labels": [str(value) for value in source_counts.index],
            "counts": [int(value) for value in source_counts.tolist()],
        },
        "metrics": model_metrics,
        "active_model": display_names.get(classifier_name, classifier_name),
    }


def parse_features(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Submit the form as a JSON object.")

    missing = [feature for feature in FEATURES if feature not in payload]
    if missing:
        raise ValueError(f"Complete all fields. Missing: {', '.join(missing)}.")
    extra = sorted(set(payload).difference(FEATURES))
    if extra:
        raise ValueError(f"Unexpected input fields: {', '.join(extra)}.")

    values = {}
    for feature in FEATURES:
        raw_value = payload[feature]
        if raw_value is None or str(raw_value).strip() == "":
            raise ValueError(f"{feature} is required.")
        if isinstance(raw_value, bool):
            raise ValueError(f"{feature} must be a number, not a boolean.")
        try:
            number = float(raw_value)
        except (TypeError, ValueError):
            raise ValueError(f"{feature} must be a number.") from None
        if not math.isfinite(number):
            raise ValueError(f"{feature} must be a finite number.")

        if feature in INTEGER_FEATURES and not number.is_integer():
            raise ValueError(f"{feature} must be a whole number.")
        if feature in VALUE_LIMITS:
            minimum, maximum = VALUE_LIMITS[feature]
            if not minimum <= number <= maximum:
                raise ValueError(
                    f"{feature} must be between {minimum} and {maximum}."
                )
        if feature in CATEGORICAL_OPTIONS and int(number) not in CATEGORICAL_OPTIONS[feature]:
            allowed = ", ".join(str(value) for value in sorted(CATEGORICAL_OPTIONS[feature]))
            raise ValueError(f"{feature} must use one of these dataset codes: {allowed}.")

        values[feature] = int(number) if feature in INTEGER_FEATURES else number
    return values


app_model, app_dataset, app_metrics = load_resources()
DASHBOARD_DATA = build_dashboard_data(app_dataset, app_metrics, app_model)
app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html", dashboard=DASHBOARD_DATA)


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    try:
        values = parse_features(payload)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    input_frame = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    prediction = int(app_model.predict(input_frame)[0])
    class_probabilities = app_model.predict_proba(input_frame)[0]
    class_scores = {
        int(class_label): float(class_probabilities[index] * 100)
        for index, class_label in enumerate(app_model.classes_)
    }
    if prediction not in (0, 1) or set(class_scores) != {0, 1}:
        raise ValueError("The trained model returned an unexpected class schema.")

    return jsonify(
        {
            "prediction": prediction,
            "prediction_label": (
                "Disease-present class" if prediction == 1 else "No-disease class"
            ),
            "model": DASHBOARD_DATA["active_model"],
            "class_scores_percent": {
                "0": class_scores[0],
                "1": class_scores[1],
            },
            "inputs": values,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
