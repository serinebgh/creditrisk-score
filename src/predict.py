"""Logique de scoring + recommandation textuelle à base de règles (pas de LLM).

Fournit une fonction unique `score_candidature` réutilisée par l'app
Streamlit et exploitable en CLI/tests, qui retourne le score, les facteurs
explicatifs principaux et une recommandation générée par des règles simples.
"""
import joblib
import numpy as np
import pandas as pd

from src.features import DISPO_WEIGHT, add_derived_features, get_feature_columns

MODEL_PATH = "models/best_model.joblib"


def _load_model(path: str = MODEL_PATH):
    return joblib.load(path)


def build_profile_dataframe(profile: dict) -> pd.DataFrame:
    df = pd.DataFrame([profile])
    df = add_derived_features(df)
    return df


def _top_factors(profile: dict, n: int = 3) -> list:
    """Identifie les facteurs métier les plus déterminants pour ce profil
    précis, par règles simples calquées sur la logique de génération."""
    factors = []

    exp = profile["experience_annees"]
    factors.append(("Expérience agricole", exp / 20.0, f"{exp:.1f} ans d'expérience"))

    adequation = profile["adequation_production"]
    factors.append((
        "Adéquation formation / production",
        adequation,
        f"score d'adéquation {adequation:.2f}",
    ))

    dispo_w = DISPO_WEIGHT.get(profile["disponibilite"], 0.1)
    factors.append((
        "Disponibilité",
        dispo_w,
        f"disponibilité « {profile['disponibilite']} »",
    ))

    motivation = profile["motivation_score"]
    factors.append((
        "Motivation exprimée",
        motivation,
        f"score de motivation {motivation:.2f}",
    ))

    budget_ratio = min(profile["budget_disponible_keur"] / (profile["surface_visee_ha"] * 4 + 1), 2) / 2
    factors.append((
        "Adéquation budget / surface",
        budget_ratio,
        f"budget {profile['budget_disponible_keur']:.0f} k€ pour {profile['surface_visee_ha']:.1f} ha",
    ))

    factors.sort(key=lambda x: x[1], reverse=True)
    return factors[:n]


def _generate_recommendation(score: float, profile: dict) -> str:
    """Recommandation textuelle générée par des règles simples (seuils +
    points faibles identifiés), sans aucun appel à un modèle de langage."""
    lines = []

    if score >= 0.7:
        lines.append("Profil globalement favorable à une transmission réussie.")
    elif score >= 0.45:
        lines.append("Profil intermédiaire : la candidature est recevable mais présente des points de vigilance.")
    else:
        lines.append("Profil fragile : un accompagnement renforcé est recommandé avant validation.")

    if profile["experience_annees"] < 3:
        lines.append("- Expérience agricole limitée : envisager une période de tutorat ou de stage préalable.")

    if profile["disponibilite"] in ("sous 1 an", "différée"):
        lines.append("- Disponibilité tardive : à anticiper dans le calendrier de transmission du cédant.")

    if profile["adequation_production"] < 0.4:
        lines.append("- Adéquation formation/production faible : une formation complémentaire ciblée serait utile.")

    budget_ratio = profile["budget_disponible_keur"] / (profile["surface_visee_ha"] * 4 + 1)
    if budget_ratio < 0.5:
        lines.append("- Budget potentiellement insuffisant au regard de la surface visée : vérifier le plan de financement.")

    if profile["motivation_score"] < 0.3:
        lines.append("- Motivation exprimée peu détaillée : recommander un entretien approfondi.")

    return "\n".join(lines)


def score_candidature(profile: dict, model_path: str = MODEL_PATH) -> dict:
    """Calcule le score de réussite prédit, les facteurs principaux et une
    recommandation pour un profil de candidature donné (dict de features brutes)."""
    pipeline = _load_model(model_path)
    df = build_profile_dataframe(profile)
    feature_cols = get_feature_columns()

    proba = float(pipeline.predict_proba(df[feature_cols])[0, 1])
    factors = _top_factors(profile)
    recommendation = _generate_recommendation(proba, profile)

    return {
        "score": proba,
        "top_factors": factors,
        "recommendation": recommendation,
    }


if __name__ == "__main__":
    demo_profile = {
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
    result = score_candidature(demo_profile)
    print(f"Score prédit : {result['score']:.2%}")
    print("Facteurs principaux :")
    for name, weight, detail in result["top_factors"]:
        print(f"  - {name} ({weight:.2f}) : {detail}")
    print("\nRecommandation :")
    print(result["recommendation"])
