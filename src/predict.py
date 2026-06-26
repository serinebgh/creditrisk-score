"""Logique de scoring + recommandation textuelle à base de règles (pas de LLM).

Fournit une fonction unique `score_credit` réutilisée par l'app Streamlit et
exploitable en CLI/tests, qui retourne le score, les facteurs explicatifs
principaux et une recommandation générée par des règles simples.
"""
import joblib
import numpy as np
import pandas as pd

from src.features import SITUATION_WEIGHT, add_derived_features, get_feature_columns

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

    anciennete = profile["anciennete_emploi_annees"]
    factors.append(("Ancienneté professionnelle", anciennete / 20.0, f"{anciennete:.1f} ans d'ancienneté"))

    adequation = profile["adequation_revenu_credit"]
    factors.append((
        "Adéquation profil / capacité de remboursement",
        adequation,
        f"score d'adéquation {adequation:.2f}",
    ))

    situation_w = SITUATION_WEIGHT.get(profile["situation_emploi"], 0.1)
    factors.append((
        "Situation professionnelle",
        situation_w,
        f"situation « {profile['situation_emploi']} »",
    ))

    qualite = profile["qualite_dossier_score"]
    factors.append((
        "Qualité du dossier",
        qualite,
        f"score de qualité du dossier {qualite:.2f}",
    ))

    taux_couverture = min(
        (profile["revenu_mensuel_eur"] * 12) / (profile["montant_pret_keur"] * 1000 + 1), 2
    ) / 2
    factors.append((
        "Capacité de remboursement (revenu / montant)",
        taux_couverture,
        f"revenu {profile['revenu_mensuel_eur']:.0f} €/mois pour un prêt de {profile['montant_pret_keur']:.0f} k€",
    ))

    factors.sort(key=lambda x: x[1], reverse=True)
    return factors[:n]


def _generate_recommendation(score: float, profile: dict) -> str:
    """Recommandation textuelle générée par des règles simples (seuils +
    points faibles identifiés), sans aucun appel à un modèle de langage."""
    lines = []

    if score >= 0.7:
        lines.append("Profil globalement favorable à l'octroi du crédit.")
    elif score >= 0.45:
        lines.append("Profil intermédiaire : le dossier est recevable mais présente des points de vigilance.")
    else:
        lines.append("Profil à risque : une analyse complémentaire est recommandée avant validation.")

    if profile["anciennete_emploi_annees"] < 1:
        lines.append("- Ancienneté professionnelle très faible : envisager des garanties ou un co-emprunteur.")

    if profile["situation_emploi"] in ("CDD", "sans emploi"):
        lines.append("- Situation professionnelle instable : à anticiper dans l'analyse du risque de défaut.")

    if profile["adequation_revenu_credit"] < 0.4:
        lines.append("- Adéquation profil/capacité de remboursement faible : vérifier la cohérence du dossier.")

    taux_couverture = (profile["revenu_mensuel_eur"] * 12) / (profile["montant_pret_keur"] * 1000 + 1)
    if taux_couverture < 0.05:
        lines.append("- Taux d'endettement potentiellement élevé au regard du montant emprunté : vérifier le plan de financement.")

    if profile["qualite_dossier_score"] < 0.3:
        lines.append("- Dossier peu détaillé : recommander un entretien approfondi avec le conseiller.")

    return "\n".join(lines)


def score_credit(profile: dict, model_path: str = MODEL_PATH) -> dict:
    """Calcule le score de réussite de remboursement prédit, les facteurs
    principaux et une recommandation pour un profil de demande de crédit donné
    (dict de features brutes)."""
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
    result = score_credit(demo_profile)
    print(f"Score prédit : {result['score']:.2%}")
    print("Facteurs principaux :")
    for name, weight, detail in result["top_factors"]:
        print(f"  - {name} ({weight:.2f}) : {detail}")
    print("\nRecommandation :")
    print(result["recommendation"])
