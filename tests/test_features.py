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
        "experience_annees": [5.0, 10.0, np.nan],
        "surface_visee_ha": [20.0, 0.0, 15.0],
        "budget_disponible_keur": [100.0, 50.0, 30.0],
        "motivation_score": [0.6, 0.3, 0.5],
        "adequation_production": [0.7, 0.2, 0.4],
        "formation": ["BTSA", "Master", "aucune"],
        "production_visee": ["bio", "élevage", "polyculture"],
        "disponibilite": ["immédiate", "différée", "sous 6 mois"],
        "region": ["Bretagne", "Occitanie", "Normandie"],
        "transmission_reussie": [1, 0, 0],
    })


def test_clean_dataset_drops_missing_required(sample_df):
    cleaned = clean_dataset(sample_df)
    assert cleaned["experience_annees"].isna().sum() == 0
    assert len(cleaned) == 2


def test_add_derived_features_creates_expected_columns(sample_df):
    df = clean_dataset(sample_df)
    df = add_derived_features(df)
    for col in ["ratio_experience_surface", "ratio_budget_surface", "score_adequation_globale"]:
        assert col in df.columns
    # surface 0 ne doit pas provoquer de division par zéro (NaN/inf)
    assert np.isfinite(df["ratio_experience_surface"]).all()
    assert np.isfinite(df["ratio_budget_surface"]).all()


def test_score_adequation_globale_bounds(sample_df):
    df = prepare_features(sample_df)
    assert (df["score_adequation_globale"] >= 0).all()
    assert (df["score_adequation_globale"] <= 1).all()


def test_preprocessing_pipeline_produces_numeric_matrix(sample_df):
    df = prepare_features(sample_df)
    preprocessor = build_preprocessing_pipeline()
    X = preprocessor.fit_transform(df[get_feature_columns()])
    assert X.shape[0] == len(df)
    assert np.isfinite(X.toarray() if hasattr(X, "toarray") else X).all()
