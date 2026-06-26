"""Explicabilité du modèle AgriMatch Score : feature importance + graphique.

Utilise les feature_importances_ natives du modèle sélectionné (Random Forest
par défaut). Le module reste générique : si le meilleur modèle n'expose pas
feature_importances_ (ex: SVM ou LogisticRegression), on retombe sur les
coefficients absolus ou une permutation importance.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.features import TARGET_COL, get_feature_columns, prepare_features
from src.train import load_data


def get_output_feature_names(preprocessor) -> list:
    return list(preprocessor.get_feature_names_out())


def compute_feature_importance(pipeline, X_test=None, y_test=None) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = get_output_feature_names(preprocessor)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).ravel()
    else:
        if X_test is None or y_test is None:
            raise ValueError("Permutation importance nécessite X_test/y_test")
        result = permutation_importance(pipeline, X_test, y_test, n_repeats=10, random_state=42)
        importances = result.importances_mean

    df_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False)
    return df_importance


def plot_feature_importance(df_importance: pd.DataFrame, top_n: int = 15, out_path: str = "reports/feature_importance.png"):
    top = df_importance.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["importance"], color="#4a7c3f")
    plt.xlabel("Importance")
    plt.title("CreditRisk Score — Importance des variables (Random Forest)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Graphique sauvegardé : {out_path}")


def main():
    pipeline = joblib.load("models/best_model.joblib")

    df = load_data()
    df = prepare_features(df)
    feature_cols = get_feature_columns()
    X = df[feature_cols]
    y = df[TARGET_COL]

    df_importance = compute_feature_importance(pipeline, X, y)
    df_importance.to_csv("reports/feature_importance.csv", index=False)
    print(df_importance.head(15).to_string(index=False))

    plot_feature_importance(df_importance)


if __name__ == "__main__":
    main()
