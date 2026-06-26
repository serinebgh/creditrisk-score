"""Pipeline de feature engineering pour CreditRisk Score.

Construit les features dérivées métier, encode les variables catégorielles
et assemble un ColumnTransformer scikit-learn réutilisable en entraînement
comme en inférence.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "remboursement_reussi"

RAW_NUMERIC_COLS = [
    "anciennete_emploi_annees",
    "montant_pret_keur",
    "revenu_mensuel_eur",
    "qualite_dossier_score",
    "adequation_revenu_credit",
]
RAW_CATEGORICAL_COLS = ["niveau_etude", "type_credit", "situation_emploi", "region"]

DERIVED_NUMERIC_COLS = [
    "ratio_anciennete_montant",
    "taux_endettement",
    "score_solvabilite_globale",
]

ALL_NUMERIC_COLS = RAW_NUMERIC_COLS + DERIVED_NUMERIC_COLS

SITUATION_WEIGHT = {"CDI": 1.0, "indépendant": 0.6, "CDD": 0.4, "sans emploi": 0.1}


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les features dérivées métier au dataframe (copie, non destructif)."""
    out = df.copy()

    out["ratio_anciennete_montant"] = out["anciennete_emploi_annees"] / (out["montant_pret_keur"] + 1)

    # capacité de remboursement : revenu annuel rapporté au montant du prêt
    out["taux_endettement"] = (out["revenu_mensuel_eur"] * 12) / (out["montant_pret_keur"] * 1000 + 1)

    situation_weight = out["situation_emploi"].map(SITUATION_WEIGHT).fillna(0.1)
    out["score_solvabilite_globale"] = (
        0.5 * out["adequation_revenu_credit"] + 0.3 * situation_weight + 0.2 * out["qualite_dossier_score"]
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
