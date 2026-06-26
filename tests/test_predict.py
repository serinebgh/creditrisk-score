from src.predict import score_credit

BASE_PROFILE = {
    "anciennete_emploi_annees": 6.0,
    "niveau_etude": "bac+3",
    "type_credit": "immobilier",
    "montant_pret_keur": 25.0,
    "situation_emploi": "CDI",
    "revenu_mensuel_eur": 2800.0,
    "region": "Ile-de-France",
    "qualite_dossier_score": 0.65,
    "adequation_revenu_credit": 0.6,
}


def test_score_is_a_valid_probability():
    result = score_credit(BASE_PROFILE)
    assert 0.0 <= result["score"] <= 1.0


def test_top_factors_returns_three_items():
    result = score_credit(BASE_PROFILE)
    assert len(result["top_factors"]) == 3


def test_weak_profile_triggers_warning_recommendation():
    weak_profile = dict(BASE_PROFILE)
    weak_profile.update({
        "anciennete_emploi_annees": 0.0,
        "situation_emploi": "sans emploi",
        "adequation_revenu_credit": 0.1,
        "qualite_dossier_score": 0.05,
    })
    result = score_credit(weak_profile)
    assert "vigilance" in result["recommendation"] or "risque" in result["recommendation"]
    assert "Ancienneté professionnelle très faible" in result["recommendation"]
