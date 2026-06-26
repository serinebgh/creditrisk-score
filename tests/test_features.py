import numpy as np
import pandas as pd
import pytest

from src.features import (
    add_derived_features,
    build_preprocessing_pipeline,
    clean_dataset,
    get_feature_columns,
    prepare_features,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "anciennete_emploi_annees": [5.0, 10.0, np.nan],
        "montant_pret_keur": [20.0, 0.0, 15.0],
        "revenu_mensuel_eur": [2500.0, 1800.0, 1200.0],
        "qualite_dossier_score": [0.6, 0.3, 0.5],
        "adequation_revenu_credit": [0.7, 0.2, 0.4],
        "niveau_etude": ["bac+3", "bac+5", "aucun"],
        "type_credit": ["immobilier", "auto", "consommation"],
        "situation_emploi": ["CDI", "sans emploi", "CDD"],
        "region": ["Ile-de-France", "Occitanie", "Normandie"],
        "remboursement_reussi": [1, 0, 0],
    })


def test_clean_dataset_drops_missing_required(sample_df):
    cleaned = clean_dataset(sample_df)
    assert cleaned["anciennete_emploi_annees"].isna().sum() == 0
    assert len(cleaned) == 2


def test_add_derived_features_creates_expected_columns(sample_df):
    df = clean_dataset(sample_df)
    df = add_derived_features(df)
    for col in ["ratio_anciennete_montant", "taux_endettement", "score_solvabilite_globale"]:
        assert col in df.columns
    # montant 0 ne doit pas provoquer de division par zéro (NaN/inf)
    assert np.isfinite(df["ratio_anciennete_montant"]).all()
    assert np.isfinite(df["taux_endettement"]).all()


def test_score_solvabilite_globale_bounds(sample_df):
    df = prepare_features(sample_df)
    assert (df["score_solvabilite_globale"] >= 0).all()
    assert (df["score_solvabilite_globale"] <= 1).all()


def test_preprocessing_pipeline_produces_numeric_matrix(sample_df):
    df = prepare_features(sample_df)
    preprocessor = build_preprocessing_pipeline()
    X = preprocessor.fit_transform(df[get_feature_columns()])
    assert X.shape[0] == len(df)
    assert np.isfinite(X.toarray() if hasattr(X, "toarray") else X).all()
