"""Entraîne et compare plusieurs modèles de classification pour AgriMatch Score.

Compare Logistic Regression (baseline), Random Forest, SVM et Gradient
Boosting via validation croisée, puis sauvegarde le meilleur pipeline complet
(préprocesseur + modèle) avec joblib.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.features import TARGET_COL, build_preprocessing_pipeline, get_feature_columns, prepare_features

MODELS = {
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
    "svm": SVC(kernel="rbf", probability=True, random_state=42),
    "gradient_boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=42),
}

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def load_data(path: str = "data/raw/candidatures_fermes.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def evaluate_with_cv(model, X, y, cv_folds: int = 5) -> dict:
    pipeline = Pipeline([
        ("preprocessor", build_preprocessing_pipeline()),
        ("model", model),
    ])
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_results = cross_validate(pipeline, X, y, cv=skf, scoring=SCORING, n_jobs=-1)
    return {metric: float(np.mean(cv_results[f"test_{metric}"])) for metric in SCORING}


def main():
    df = load_data()
    df = prepare_features(df)
    feature_cols = get_feature_columns()

    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("=== Comparaison des modèles (validation croisée 5-fold sur le train) ===")
    cv_summary = {}
    for name, model in MODELS.items():
        scores = evaluate_with_cv(model, X_train, y_train)
        cv_summary[name] = scores
        print(f"\n[{name}]")
        for metric, val in scores.items():
            print(f"  {metric}: {val:.4f}")

    best_name = max(cv_summary, key=lambda n: cv_summary[n]["roc_auc"])
    print(f"\n=== Meilleur modèle (selon AUC-ROC en CV) : {best_name} ===")

    best_pipeline = Pipeline([
        ("preprocessor", build_preprocessing_pipeline()),
        ("model", MODELS[best_name]),
    ])
    best_pipeline.fit(X_train, y_train)

    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]

    test_metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    print("\n=== Performance sur le jeu de test (hold-out) ===")
    for metric, val in test_metrics.items():
        print(f"  {metric}: {val:.4f}")

    joblib.dump(best_pipeline, "models/best_model.joblib")
    with open("models/metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_model": best_name,
            "cv_summary": cv_summary,
            "test_metrics": test_metrics,
        }, f, indent=2, ensure_ascii=False)

    print("\nModèle sauvegardé dans models/best_model.joblib")
    print("Métriques sauvegardées dans models/metrics.json")


if __name__ == "__main__":
    main()
