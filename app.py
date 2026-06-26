"""AgriMatch Score — interface de démonstration Streamlit.

Saisie d'un profil de candidature de reprise de ferme et affichage du score
prédit, des facteurs explicatifs et d'une recommandation. Tout tourne en
local, aucun appel réseau ni API.
"""
import streamlit as st

from src.features import DISPO_WEIGHT
from src.generate_data import FORMATIONS, PRODUCTIONS, REGIONS
from src.predict import score_candidature

st.set_page_config(page_title="AgriMatch Score", page_icon="🌾", layout="centered")

st.title("🌾 AgriMatch Score")
st.caption("Scoring de candidatures pour la reprise de fermes agricoles — démo locale, sans API externe")

with st.form("profile_form"):
    col1, col2 = st.columns(2)

    with col1:
        experience_annees = st.number_input("Années d'expérience agricole", 0.0, 40.0, 5.0, 0.5)
        formation = st.selectbox("Formation", FORMATIONS, index=1)
        production_visee = st.selectbox("Type de production visé", PRODUCTIONS)
        surface_visee_ha = st.number_input("Surface du projet (ha)", 1.0, 300.0, 25.0, 1.0)
        region = st.selectbox("Région", REGIONS)

    with col2:
        disponibilite = st.selectbox("Disponibilité", list(DISPO_WEIGHT.keys()))
        budget_disponible_keur = st.number_input("Budget disponible (k€)", 0.0, 1000.0, 120.0, 5.0)
        adequation_production = st.slider(
            "Adéquation formation / production visée", 0.0, 1.0, 0.5, 0.05,
            help="Auto-évaluation de la cohérence entre votre formation et le type de production visé.",
        )
        motivation_texte = st.text_area(
            "Lettre de motivation (texte libre)",
            "Je souhaite reprendre une exploitation pour développer un projet durable, "
            "ancré dans le terroir local et les circuits courts.",
            height=100,
        )

    submitted = st.form_submit_button("Calculer le score")

if submitted:
    keywords = [
        "transmission", "exploitation", "autonomie", "durable", "filière",
        "circuits courts", "investissement", "passion", "terroir", "agroécologie",
    ]
    length_score = min(len(motivation_texte) / 250.0, 1.0)
    kw_score = min(sum(1 for kw in keywords if kw in motivation_texte.lower()) / 4.0, 1.0)
    motivation_score = round(0.4 * length_score + 0.6 * kw_score, 3)

    profile = {
        "experience_annees": experience_annees,
        "formation": formation,
        "production_visee": production_visee,
        "surface_visee_ha": surface_visee_ha,
        "disponibilite": disponibilite,
        "budget_disponible_keur": budget_disponible_keur,
        "region": region,
        "motivation_texte": motivation_texte,
        "motivation_score": motivation_score,
        "adequation_production": adequation_production,
    }

    result = score_candidature(profile)
    score = result["score"]

    st.divider()
    st.subheader("Résultat")
    st.metric("Score de réussite prédit", f"{score:.1%}")
    st.progress(min(max(score, 0.0), 1.0))

    st.subheader("Facteurs déterminants")
    for name, weight, detail in result["top_factors"]:
        st.write(f"**{name}** — {detail} (poids relatif : {weight:.2f})")

    st.subheader("Recommandation")
    st.info(result["recommendation"])

    st.caption(
        "⚠️ Score calculé sur un modèle entraîné avec des données synthétiques. "
        "À usage de démonstration uniquement — ne remplace pas une évaluation terrain."
    )
