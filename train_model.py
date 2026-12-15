"""Train the Coffee & Health models and write the shipped pipeline + metrics.

Run from the repository root:

    python train_model.py

Outputs
-------
models/coffee_health_pipeline.joblib : the single artifact the app loads.
models/metrics.json                  : held-out scores for the app's Model tab.

The pipeline takes a DataFrame with exactly these columns, which is exactly
what the app collects:

    Age, Gender, Coffee_Intake, Sleep_Hours, BMI, Heart_Rate,
    Physical_Activity_Hours

and predicts two labels: Sleep_Quality (Poor/Fair/Good/Excellent) and
Stress_Level (Low/Medium/High).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "synthetic_coffee_health_10000.csv"
MODELS_DIR = ROOT / "models"

NUM_FEATURES = [
    "Age",
    "Coffee_Intake",
    "Sleep_Hours",
    "BMI",
    "Heart_Rate",
    "Physical_Activity_Hours",
]
CAT_FEATURES = ["Gender"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGETS = ["Sleep_Quality", "Stress_Level"]
QUALITY_CLASSES = ["Poor", "Fair", "Good", "Excellent"]
STRESS_CLASSES = ["Low", "Medium", "High"]
GENDERS = ["Female", "Male", "Other"]


def build_pipeline(estimator) -> Pipeline:
    """Preprocessing + a multi-output classifier, as one serialisable object."""
    prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUM_FEATURES),
            (
                "cat",
                OneHotEncoder(
                    categories=[GENDERS],
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                CAT_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("prep", prep),
            ("model", MultiOutputClassifier(estimator)),
        ]
    )


def score(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.DataFrame) -> dict:
    pred = pipeline.predict(X_test)
    out: dict = {"targets": {}}
    for i, target in enumerate(TARGETS):
        y_true = y_test[target]
        y_pred = pred[:, i]
        labels = QUALITY_CLASSES if target == "Sleep_Quality" else STRESS_CLASSES
        baseline = float(y_true.value_counts(normalize=True).max())
        out["targets"][target] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "baseline_accuracy": baseline,
            "labels": labels,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
            "support": {lab: int((y_true == lab).sum()) for lab in labels},
        }
    # A row counts as correct only when both labels are right.
    out["both_correct"] = float(np.all(pred == y_test[TARGETS].to_numpy(), axis=1).mean())
    return out


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    missing = [c for c in FEATURES + TARGETS if c not in df.columns]
    if missing:
        raise SystemExit(f"dataset is missing columns: {missing}")

    X = df[FEATURES].copy()
    y = df[TARGETS].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    shipped = build_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    )
    shipped.fit(X_train, y_train)

    # Same comparison the notebook ran, kept for the Model tab. Only the
    # random forest is shipped.
    comparison = build_pipeline(
        DecisionTreeClassifier(random_state=42, max_depth=5)
    )
    comparison.fit(X_train, y_train)

    shipped_scores = score(shipped, X_test, y_test)
    tree_scores = score(comparison, X_test, y_test)

    # Feature importance averaged over the two outputs.
    prep = shipped.named_steps["prep"]
    names = list(prep.get_feature_names_out())
    importances = np.mean(
        [est.feature_importances_ for est in shipped.named_steps["model"].estimators_],
        axis=0,
    )
    order = np.argsort(importances)[::-1]
    feature_importance = [
        {"feature": names[i], "importance": float(importances[i])} for i in order
    ]

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": FEATURES,
        "numeric_features": NUM_FEATURES,
        "categorical_features": CAT_FEATURES,
        "targets": TARGETS,
        "shipped_model": "Random Forest (200 trees, max_depth=10, min_samples_leaf=2)",
        "shipped": shipped_scores,
        "decision_tree": tree_scores,
        "feature_importance": feature_importance,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(shipped, MODELS_DIR / "coffee_health_pipeline.joblib", compress=3)
    (MODELS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    for name, s in (("random forest", shipped_scores), ("decision tree", tree_scores)):
        line = ", ".join(
            f"{t}: acc {v['accuracy']:.4f} / f1 {v['macro_f1']:.4f} / base {v['baseline_accuracy']:.4f}"
            for t, v in s["targets"].items()
        )
        print(f"{name:14s} {line} | both correct {s['both_correct']:.4f}")


if __name__ == "__main__":
    main()
