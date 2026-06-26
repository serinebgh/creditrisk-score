"""CreditRisk Score — interface de démonstration Streamlit, style banque pro.

Saisie d'un profil de demande de crédit et affichage du score de réussite de
remboursement prédit, des facteurs explicatifs et d'une recommandation. Tout
tourne en local, aucun appel réseau ni API.
"""
import streamlit as st

from src.features import SITUATION_WEIGHT
from src.generate_data import NIVEAUX_ETUDE, TYPES_CREDIT, REGIONS
from src.predict import score_credit

st.set_page_config(page_title="CreditRisk Score", page_icon="🏦", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #F4F6F8; }
    #MainMenu, footer, header {visibility: hidden;}

    .bank-header {
        background: linear-gradient(90deg, #0B3D61 0%, #14507F 100%);
        padding: 28px 36px;
        border-radius: 10px;
        color: white;
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .bank-header h1 {
        font-size: 28px;
        margin: 0;
        font-weight: 700;
        letter-spacing: 0.3px;
    }
    .bank-header p {
        margin: 4px 0 0 0;
        color: #CFE0EE;
        font-size: 14px;
    }
    .bank-badge {
        background: rgba(255,255,255,0.12);
        border: 1px solid rgba(255,255,255,0.25);
        border-radius: 6px;
        padding: 6px 14px;
        font-size: 12px;
        color: #CFE0EE;
    }

    .card {
        background: white;
        border-radius: 10px;
        padding: 24px 28px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        border: 1px solid #E4E8EC;
        margin-bottom: 20px;
    }
    .card h3 {
        margin-top: 0;
        color: #0B3D61;
        font-size: 17px;
        border-bottom: 1px solid #E4E8EC;
        padding-bottom: 10px;
        margin-bottom: 16px;
    }

    .score-box {
        text-align: center;
        padding: 18px 10px 22px 10px;
    }
    .score-value {
        font-size: 52px;
        font-weight: 800;
        line-height: 1;
    }
    .score-label {
        font-size: 13px;
        color: #5A6B7A;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-bottom: 6px;
    }
    .score-tag {
        display: inline-block;
        margin-top: 10px;
        padding: 5px 16px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
    }

    .factor-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 0;
        border-bottom: 1px solid #EFF2F4;
    }
    .factor-row:last-child { border-bottom: none; }
    .factor-name { font-weight: 600; color: #1A2B3A; font-size: 14px; }
    .factor-detail { color: #6B7785; font-size: 12.5px; }
    .factor-weight {
        font-weight: 700;
        color: #0B3D61;
        font-size: 14px;
        min-width: 48px;
        text-align: right;
    }

    .reco-box {
        background: #F0F5FA;
        border-left: 4px solid #0B3D61;
        padding: 14px 18px;
        border-radius: 6px;
        font-size: 14px;
        line-height: 1.6;
        color: #1A2B3A;
        white-space: pre-line;
    }

    .disclaimer {
        font-size: 12px;
        color: #8A97A3;
        margin-top: 18px;
        text-align: center;
    }

    div[data-testid="stFormSubmitButton"] button {
        background-color: #0B3D61;
        color: white;
        border-radius: 6px;
        font-weight: 600;
        padding: 0.5rem 1.6rem;
        border: none;
    }
    div[data-testid="stFormSubmitButton"] button:hover {
        background-color: #14507F;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="bank-header">
        <div>
            <h1>🏦 CreditRisk Score</h1>
            <p>Outil interne d'aide à la décision — évaluation du risque de crédit</p>
        </div>
        <div class="bank-badge">Démo locale · Modèle ML interne</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### À propos")
    st.write(
        "**CreditRisk Score** estime la probabilité de remboursement réussi "
        "d'une demande de crédit à partir du profil de l'emprunteur, à l'aide "
        "d'un modèle Random Forest entraîné localement."
    )
    st.markdown("---")
    st.markdown("### Modèle utilisé")
    st.write("Random Forest (scikit-learn)")
    st.write("Entraîné sur données synthétiques")
    st.markdown("---")
    st.warning(
        "⚠️ Outil de démonstration. Les données d'entraînement sont "
        "synthétiques — ne remplace pas une analyse crédit réelle ni une "
        "décision réglementaire."
    )

col_form, col_result = st.columns([1.1, 1], gap="large")

with col_form:
    st.markdown('<div class="card"><h3>Profil de la demande</h3>', unsafe_allow_html=True)
    with st.form("profile_form"):
        c1, c2 = st.columns(2)

        with c1:
            anciennete_emploi_annees = st.number_input("Ancienneté professionnelle (années)", 0.0, 40.0, 5.0, 0.5)
            niveau_etude = st.selectbox("Niveau d'étude", NIVEAUX_ETUDE, index=1)
            type_credit = st.selectbox("Type de crédit", TYPES_CREDIT)
            montant_pret_keur = st.number_input("Montant du prêt (k€)", 1.0, 300.0, 25.0, 1.0)
            region = st.selectbox("Région", REGIONS)

        with c2:
            situation_emploi = st.selectbox("Situation professionnelle", list(SITUATION_WEIGHT.keys()))
            revenu_mensuel_eur = st.number_input("Revenu mensuel (€)", 500.0, 15000.0, 2800.0, 100.0)
            adequation_revenu_credit = st.slider(
                "Adéquation profil / capacité de remboursement", 0.0, 1.0, 0.5, 0.05,
                help="Auto-évaluation de la cohérence entre le profil socio-professionnel et le crédit demandé.",
            )
            objet_pret_texte = st.text_area(
                "Description du projet",
                "Mon projet est financièrement solide, avec un apport personnel et des "
                "revenus réguliers permettant un remboursement stable.",
                height=88,
            )

        submitted = st.form_submit_button("Calculer le score")
    st.markdown("</div>", unsafe_allow_html=True)

with col_result:
    if not submitted:
        st.markdown(
            """
            <div class="card">
                <h3>Résultat</h3>
                <p style="color:#8A97A3; font-size:14px;">
                Renseignez le profil à gauche puis cliquez sur
                <strong>Calculer le score</strong> pour obtenir l'évaluation.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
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

        if score >= 0.7:
            color, tag_bg, tag_text = "#1E8E3E", "#E6F4EA", "Risque faible"
        elif score >= 0.45:
            color, tag_bg, tag_text = "#B8860B", "#FBF1DA", "Risque modéré"
        else:
            color, tag_bg, tag_text = "#C5221F", "#FBE7E6", "Risque élevé"

        st.markdown(
            f"""
            <div class="card">
                <h3>Résultat</h3>
                <div class="score-box">
                    <div class="score-label">Probabilité de remboursement</div>
                    <div class="score-value" style="color:{color};">{score:.0%}</div>
                    <span class="score-tag" style="background:{tag_bg}; color:{color};">{tag_text}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        factors_html = "".join(
            f"""
            <div class="factor-row">
                <div>
                    <div class="factor-name">{name}</div>
                    <div class="factor-detail">{detail}</div>
                </div>
                <div class="factor-weight">{weight:.2f}</div>
            </div>
            """
            for name, weight, detail in result["top_factors"]
        )
        st.markdown(
            f'<div class="card"><h3>Facteurs déterminants</h3>{factors_html}</div>',
            unsafe_allow_html=True,
        )

        reco_html = result["recommendation"].replace("\n", "<br>")
        st.markdown(
            f"""
            <div class="card">
                <h3>Recommandation</h3>
                <div class="reco-box">{reco_html}</div>
                <div class="disclaimer">
                    Score calculé sur un modèle entraîné avec des données synthétiques —
                    à usage de démonstration uniquement.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
