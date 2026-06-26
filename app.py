"""CreditRisk Score — interface de démonstration Streamlit, style sobre bancaire.

Saisie d'un profil de demande de crédit et affichage du score de réussite de
remboursement prédit, des facteurs explicatifs et d'une recommandation. Tout
tourne en local, aucun appel réseau ni API, aucune police/CDN externe.
"""
import streamlit as st

from src.features import SITUATION_WEIGHT
from src.generate_data import NIVEAUX_ETUDE, TYPES_CREDIT, REGIONS
from src.predict import score_credit

st.set_page_config(page_title="CreditRisk Score", page_icon=None, layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ink: #16212E;
        --ink-soft: #4A5A6A;
        --muted: #8A95A1;
        --line: #E2E6EA;
        --bg: #FAFBFC;
        --accent: #16212E;
        --accent-2: #9B8348;
        --ok: #2E6B4F;
        --warn: #8A6A1E;
        --risk: #9B3B34;
    }
    html, body, [class*="css"] {
        font-family: Georgia, "Times New Roman", -apple-system, "Segoe UI", Helvetica, Arial, serif;
    }
    .stApp { background-color: var(--bg); }
    #MainMenu, footer, header {visibility: hidden;}
    .block-container { padding-top: 0; max-width: 1140px; }

    /* ---- Top bar ---- */
    .topbar {
        background: var(--ink);
        margin: 0 -1rem 0 -1rem;
        padding: 10px 40px;
        color: #C9D1D9;
        font-size: 12px;
        letter-spacing: 0.3px;
        display: flex;
        justify-content: space-between;
    }

    /* ---- Header ---- */
    .site-header {
        background: #FFFFFF;
        border-bottom: 1px solid var(--line);
        margin: 0 -1rem 0 -1rem;
        padding: 22px 40px 18px 40px;
        display: flex;
        align-items: baseline;
        justify-content: space-between;
    }
    .brand { font-size: 21px; font-weight: 400; color: var(--ink); letter-spacing: 0.2px; }
    .brand b { font-weight: 700; }
    .nav-links { display: flex; gap: 30px; font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
    .nav-links span { font-size: 13px; color: var(--ink-soft); padding-bottom: 4px; }
    .nav-links span.active { color: var(--ink); border-bottom: 1px solid var(--accent-2); }

    .page-title-row {
        margin: 26px 0 22px 0;
        font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    }
    .page-eyebrow {
        text-transform: uppercase;
        letter-spacing: 1.2px;
        font-size: 11px;
        color: var(--accent-2);
        font-weight: 600;
        margin-bottom: 6px;
    }
    .page-title { font-size: 24px; font-weight: 600; color: var(--ink); margin: 0; font-family: Georgia, serif; }
    .page-subtitle { font-size: 13.5px; color: var(--ink-soft); margin-top: 4px; max-width: 640px; font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }

    /* ---- Cards ---- */
    .card {
        background: white;
        border: 1px solid var(--line);
        padding: 24px 28px;
        margin-bottom: 18px;
        font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    }
    .card h3 {
        margin: 0 0 18px 0;
        color: var(--ink);
        font-size: 12.5px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        padding-bottom: 12px;
        border-bottom: 1px solid var(--line);
    }
    .subsection-label {
        text-transform: uppercase;
        letter-spacing: 0.7px;
        font-size: 10.5px;
        font-weight: 700;
        color: var(--muted);
        margin: 0 0 6px 0;
    }

    /* ---- Score ---- */
    .score-row { display: flex; align-items: flex-end; gap: 14px; margin-bottom: 6px; }
    .score-value { font-size: 44px; font-weight: 700; line-height: 1; font-family: Georgia, serif; }
    .score-of { font-size: 13px; color: var(--muted); padding-bottom: 6px; }
    .score-bar-bg { background: #EEF0F2; height: 4px; margin: 14px 0 10px 0; }
    .score-bar-fill { height: 100%; }
    .score-tag {
        display: inline-block;
        padding: 3px 10px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.4px;
        text-transform: uppercase;
        border: 1px solid currentColor;
    }
    .score-caption { font-size: 12.5px; color: var(--ink-soft); margin-top: 12px; }

    /* ---- Factors ---- */
    .factor { padding: 11px 0; border-bottom: 1px solid #EFF1F3; }
    .factor:last-child { border-bottom: none; padding-bottom: 0; }
    .factor-top { display: flex; justify-content: space-between; align-items: baseline; }
    .factor-name { font-weight: 600; color: var(--ink); font-size: 13px; }
    .factor-pct { font-weight: 700; color: var(--ink); font-size: 13px; font-family: Georgia, serif; }
    .factor-detail { color: var(--muted); font-size: 12px; margin-top: 3px; }
    .factor-bar-bg { background: #EEF0F2; height: 3px; margin-top: 7px; }
    .factor-bar-fill { background: var(--ink); height: 100%; }

    /* ---- Recommendation ---- */
    .reco-box {
        border-left: 2px solid var(--accent-2);
        padding: 4px 0 4px 16px;
        font-size: 13.5px;
        line-height: 1.7;
        color: var(--ink);
        white-space: pre-line;
    }

    .placeholder-card { padding: 50px 10px; color: var(--muted); text-align: center; font-size: 13.5px; }

    .legal-footer {
        margin-top: 30px;
        border-top: 1px solid var(--line);
        padding: 18px 0 30px 0;
        font-size: 11px;
        color: var(--muted);
        line-height: 1.7;
        font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    }

    /* ---- Streamlit widget tweaks ---- */
    div[data-testid="stFormSubmitButton"] button {
        background-color: var(--ink);
        color: white;
        border-radius: 0;
        font-weight: 600;
        font-size: 13px;
        padding: 0.55rem 1.8rem;
        border: none;
        letter-spacing: 0.3px;
    }
    div[data-testid="stFormSubmitButton"] button:hover {
        background-color: #2A3B4D;
        color: white;
    }
    .stTextArea textarea, .stNumberInput input, div[data-baseweb="select"] > div {
        border-radius: 2px !important;
        border-color: var(--line) !important;
    }
    label { font-size: 12.5px !important; font-weight: 600 !important; color: var(--ink) !important; }
    section[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid var(--line); }
    section[data-testid="stSidebar"] * { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="topbar"><span>Espace Conseiller</span><span>Session démonstration</span></div>
    <div class="site-header">
        <div class="brand"><b>BANQUE</b> DÉMO</div>
        <div class="nav-links">
            <span>Comptes</span>
            <span>Épargne</span>
            <span class="active">Crédits</span>
            <span>Assurance</span>
        </div>
    </div>
    <div class="page-title-row">
        <div class="page-eyebrow">Instruction de dossier</div>
        <h1 class="page-title">CreditRisk Score</h1>
        <div class="page-subtitle">
            Module d'aide à la décision estimant la probabilité de remboursement
            d'une demande de crédit à partir du profil de l'emprunteur.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("**À propos du module**")
    st.write(
        "CreditRisk Score estime la probabilité de remboursement réussi "
        "d'une demande de crédit à partir du profil de l'emprunteur, à l'aide "
        "d'un modèle Random Forest entraîné localement."
    )
    st.markdown("---")
    st.markdown("**Modèle utilisé**")
    st.write("Random Forest · scikit-learn")
    st.write("Entraîné sur données synthétiques")
    st.markdown("---")
    st.caption(
        "Outil de démonstration. Les données d'entraînement sont synthétiques — "
        "ne remplace pas une analyse crédit réelle ni une décision réglementaire."
    )

col_form, col_result = st.columns([1.15, 1], gap="large")

with col_form:
    st.markdown('<div class="card"><h3>Dossier de demande</h3>', unsafe_allow_html=True)
    with st.form("profile_form"):
        st.markdown('<p class="subsection-label">Profil emprunteur</p>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            anciennete_emploi_annees = st.number_input("Ancienneté professionnelle (années)", 0.0, 40.0, 5.0, 0.5)
            niveau_etude = st.selectbox("Niveau d'étude", NIVEAUX_ETUDE, index=1)
            situation_emploi = st.selectbox("Situation professionnelle", list(SITUATION_WEIGHT.keys()))
        with c2:
            revenu_mensuel_eur = st.number_input("Revenu mensuel (€)", 500.0, 15000.0, 2800.0, 100.0)
            region = st.selectbox("Région", REGIONS)

        st.markdown(
            '<p class="subsection-label" style="margin-top:14px;">Projet de financement</p>',
            unsafe_allow_html=True,
        )
        c3, c4 = st.columns(2)
        with c3:
            type_credit = st.selectbox("Type de crédit", TYPES_CREDIT)
        with c4:
            montant_pret_keur = st.number_input("Montant du prêt (k€)", 1.0, 300.0, 25.0, 1.0)

        adequation_revenu_credit = st.slider(
            "Adéquation profil / capacité de remboursement", 0.0, 1.0, 0.5, 0.05,
            help="Auto-évaluation de la cohérence entre le profil socio-professionnel et le crédit demandé.",
        )
        objet_pret_texte = st.text_area(
            "Description du projet",
            "Mon projet est financièrement solide, avec un apport personnel et des "
            "revenus réguliers permettant un remboursement stable.",
            height=80,
        )

        submitted = st.form_submit_button("Analyser le dossier")
    st.markdown("</div>", unsafe_allow_html=True)

with col_result:
    if not submitted:
        st.markdown(
            """
            <div class="card placeholder-card">
                Complétez le dossier à gauche puis cliquez sur
                <strong>Analyser le dossier</strong> pour obtenir le score.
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
            color, tag_text = "var(--ok)", "Risque faible"
        elif score >= 0.45:
            color, tag_text = "var(--warn)", "Risque modéré"
        else:
            color, tag_text = "var(--risk)", "Risque élevé"

        st.markdown(
            f"""
            <div class="card">
                <h3>Score de risque</h3>
                <div class="score-row">
                    <div class="score-value" style="color:{color};">{score:.0%}</div>
                    <div class="score-of">probabilité de remboursement</div>
                </div>
                <div class="score-bar-bg"><div class="score-bar-fill" style="width:{score*100:.0f}%; background:{color};"></div></div>
                <span class="score-tag" style="color:{color};">{tag_text}</span>
                <div class="score-caption">Estimation produite par le modèle Random Forest entraîné localement.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        factors_html = "".join(
            f"""
            <div class="factor">
                <div class="factor-top">
                    <span class="factor-name">{name}</span>
                    <span class="factor-pct">{weight:.0%}</span>
                </div>
                <div class="factor-bar-bg"><div class="factor-bar-fill" style="width:{weight*100:.0f}%;"></div></div>
                <div class="factor-detail">{detail}</div>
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
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="legal-footer">
        CreditRisk Score — outil interne de démonstration, modèle entraîné sur données 100% synthétiques.<br>
        Ne constitue pas une décision de crédit. Toute décision réelle doit faire l'objet d'une validation
        par un conseiller habilité, conformément aux obligations réglementaires en vigueur.
    </div>
    """,
    unsafe_allow_html=True,
)
