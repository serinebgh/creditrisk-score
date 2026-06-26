"""Pipeline de feature engineering pour AgriMatch Score.

Construit les features dérivées métier, encode les variables catégorielles
et assemble un ColumnTransformer scikit-learn réutilisable en entraînement
comme en inférence.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "transmission_reussie"

RAW_NUMERIC_COLS = [
    "experience_annees",
    "surface_visee_ha",
    "budget_disponible_keur",
    "motivation_score",
    "adequation_production",
]
RAW_CATEGORICAL_COLS = ["formation", "production_visee", "disponibilite", "region"]

DERIVED_NUMERIC_COLS = [
    "ratio_experience_surface",
    "ratio_budget_surface",
    "score_adequation_globale",
]

ALL_NUMERIC_COLS = RAW_NUMERIC_COLS + DERIVED_NUMERIC_COLS

DISPO_WEIGHT = {"immédiate": 1.0, "sous 6 mois": 0.7, "sous 1 an": 0.4, "différée": 0.1}


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les features dérivées métier au dataframe (copie, non destructif)."""
    out = df.copy()

    out["ratio_experience_surface"] = out["experience_annees"] / (out["surface_visee_ha"] + 1)

    out["ratio_budget_surface"] = out["budget_disponible_keur"] / (out["surface_visee_ha"] * 4 + 1)

    dispo_weight = out["disponibilite"].map(DISPO_WEIGHT).fillna(0.1)
    out["score_adequation_globale"] = (
        0.5 * out["adequation_production"] + 0.3 * dispo_weight + 0.2 * out["motivation_score"]
    )

    return out


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage basique : suppression des doublons et valeurs manquantes critiques."""
    out = df.drop_duplicates().copy()
    required = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS
    out = out.dropna(subset=required)
    return out


def build_preprocessing_pipeline() -> ColumnTransformer:
    """Construit le ColumnTransformer (normalisation + one-hot encoding)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ALL_NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), RAW_CATEGORICAL_COLS),
        ]
    )


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Étape complète : nettoyage + features dérivées. Renvoie un dataframe prêt
    à être passé au ColumnTransformer (les colonnes texte brutes et la cible
    restent présentes mais ne sont pas sélectionnées par le transformer)."""
    df = clean_dataset(df)
    df = add_derived_features(df)
    return df


def get_feature_columns() -> list:
    return ALL_NUMERIC_COLS + RAW_CATEGORICAL_COLS
