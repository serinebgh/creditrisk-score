"""CreditRisk Score — interface de démonstration Streamlit.

Saisie d'un profil de demande de crédit et affichage du score de réussite de
remboursement prédit, des facteurs explicatifs et d'une recommandation. Tout
tourne en local, aucun appel réseau ni API.
"""
import streamlit as st

from src.features import SITUATION_WEIGHT
from src.generate_data import NIVEAUX_ETUDE, TYPES_CREDIT, REGIONS
from src.predict import score_credit

st.set_page_config(page_title="CreditRisk Score", page_icon="🏦", layout="centered")

st.title("🏦 CreditRisk Score")
st.caption("Scoring de demandes de crédit bancaire — démo locale, sans API externe")

with st.form("profile_form"):
    col1, col2 = st.columns(2)

    with col1:
        anciennete_emploi_annees = st.number_input("Ancienneté professionnelle (années)", 0.0, 40.0, 5.0, 0.5)
        niveau_etude = st.selectbox("Niveau d'étude", NIVEAUX_ETUDE, index=1)
        type_credit = st.selectbox("Type de crédit", TYPES_CREDIT)
        montant_pret_keur = st.number_input("Montant du prêt (k€)", 1.0, 300.0, 25.0, 1.0)
        region = st.selectbox("Région", REGIONS)

    with col2:
        situation_emploi = st.selectbox("Situation professionnelle", list(SITUATION_WEIGHT.keys()))
        revenu_mensuel_eur = st.number_input("Revenu mensuel (€)", 500.0, 15000.0, 2800.0, 100.0)
        adequation_revenu_credit = st.slider(
            "Adéquation profil / capacité de remboursement", 0.0, 1.0, 0.5, 0.05,
            help="Auto-évaluation de la cohérence entre le profil socio-professionnel et le crédit demandé.",
        )
        objet_pret_texte = st.text_area(
            "Description du projet (texte libre)",
            "Mon projet est financièrement solide, avec un apport personnel et des "
            "revenus réguliers permettant un remboursement stable.",
            height=100,
        )

    submitted = st.form_submit_button("Calculer le score")

if submitted:
    keywords = [
        "stable", "investissement", "épargne", "remboursement", "projet",
        "apport", "garantie", "revenus réguliers", "patrimoine", "prévoyance",
    ]
    length_score = min(len(objet_pret_texte) / 250.0, 1.0)
    kw_score = min(sum(1 for kw in keywords if kw in objet_pret_texte.lower()) / 4.0, 1.0)
    qualite_dossier_score = round(0.4 * length_score + 0.6 * kw_score, 3)

    profile = {
        "anciennete_emploi_annees": anciennete_emploi_annees,
        "niveau_etude": niveau_etude,
        "type_credit": type_credit,
        "montant_pret_keur": montant_pret_keur,
        "situation_emploi": situation_emploi,
        "revenu_mensuel_eur": revenu_mensuel_eur,
        "region": region,
        "objet_pret_texte": objet_pret_texte,
        "qualite_dossier_score": qualite_dossier_score,
        "adequation_revenu_credit": adequation_revenu_credit,
    }

    result = score_credit(profile)
    score = result["score"]

    st.divider()
    st.subheader("Résultat")
    st.metric("Score de réussite de remboursement prédit", f"{score:.1%}")
    st.progress(min(max(score, 0.0), 1.0))

    st.subheader("Facteurs déterminants")
    for name, weight, detail in result["top_factors"]:
        st.write(f"**{name}** — {detail} (poids relatif : {weight:.2f})")

    st.subheader("Recommandation")
    st.info(result["recommendation"])

    st.caption(
        "⚠️ Score calculé sur un modèle entraîné avec des données synthétiques. "
        "À usage de démonstration uniquement — ne remplace pas une analyse crédit réelle."
    )
