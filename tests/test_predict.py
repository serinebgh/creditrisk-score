from src.predict import score_candidature

BASE_PROFILE = {
    "experience_annees": 6.0,
    "formation": "BTSA",
    "production_visee": "bio",
    "surface_visee_ha": 25.0,
    "disponibilite": "immédiate",
    "budget_disponible_keur": 120.0,
    "region": "Bretagne",
    "motivation_score": 0.65,
    "adequation_production": 0.6,
}


def test_score_is_a_valid_probability():
    result = score_candidature(BASE_PROFILE)
    assert 0.0 <= result["score"] <= 1.0


def test_top_factors_returns_three_items():
    result = score_candidature(BASE_PROFILE)
    assert len(result["top_factors"]) == 3


def test_weak_profile_triggers_warning_recommendation():
    weak_profile = dict(BASE_PROFILE)
    weak_profile.update({
        "experience_annees": 0.0,
        "disponibilite": "différée",
        "adequation_production": 0.1,
        "motivation_score": 0.05,
    })
    result = score_candidature(weak_profile)
    assert "vigilance" in result["recommendation"] or "fragile" in result["recommendation"]
    assert "Expérience agricole limitée" in result["recommendation"]
