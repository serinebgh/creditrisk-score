"""CreditRisk Score — interface de démonstration Streamlit, niveau site bancaire.

Saisie d'un profil de demande de crédit et affichage du score de réussite de
remboursement prédit, des facteurs explicatifs et d'une recommandation. Tout
tourne en local, aucun appel réseau ni API, aucune police/CDN externe.
"""
import streamlit as st

from src.features import SITUATION_WEIGHT
from src.generate_data import NIVEAUX_ETUDE, TYPES_CREDIT, REGIONS
from src.predict import score_credit

st.set_page_config(page_title="CreditRisk Score", page_icon="🏦", layout="wide")

FACTOR_ICONS = {
    "Ancienneté professionnelle": "💼",
    "Adéquation profil / capacité de remboursement": "🎯",
    "Situation professionnelle": "🧾",
    "Qualité du dossier": "📄",
    "Capacité de remboursement (revenu / montant)": "💶",
}

st.markdown(
    """
    <style>
    :root {
        --bn-green: #00854A;
        --bn-green-dark: #00643A;
        --bn-ink: #1C1F24;
        --bn-grey: #6B7280;
        --bn-bg: #F3F5F4;
        --bn-border: #E3E7E5;
    }
    html, body, [class*="css"] {
        font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    .stApp { background-color: var(--bn-bg); }
    #MainMenu, footer, header {visibility: hidden;}
    .block-container { padding-top: 1.2rem; max-width: 1180px; }

    /* ---- Navbar ---- */
    .navbar {
        background: #FFFFFF;
        border-bottom: 1px solid var(--bn-border);
        margin: -1.2rem -1rem 0 -1rem;
        padding: 14px 40px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .navbar-left { display: flex; align-items: center; gap: 12px; }
    .navbar-logo {
        width: 34px; height: 34px; border-radius: 8px;
        background: var(--bn-green);
        display: flex; align-items: center; justify-content: center;
        color: white; font-weight: 800; font-size: 16px;
    }
    .navbar-title { font-weight: 700; font-size: 17px; color: var(--bn-ink); }
    .navbar-sub { font-size: 11px; color: var(--bn-grey); margin-top: -2px; }
    .navbar-links { display: flex; gap: 28px; font-size: 13.5px; color: var(--bn-grey); }
    .navbar-links span.active { color: var(--bn-ink); font-weight: 600; border-bottom: 2px solid var(--bn-green); padding-bottom: 18px; }

    /* ---- Hero ---- */
    .hero {
        background: linear-gradient(120deg, #00643A 0%, #00854A 55%, #00A65C 100%);
        border-radius: 14px;
        padding: 30px 40px;
        color: white;
        margin: 22px 0 26px 0;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .hero h1 { font-size: 25px; margin: 0 0 4px 0; font-weight: 700; }
    .hero p { margin: 0; font-size: 14px; color: #D9F2E4; max-width: 520px; }
    .hero-pill {
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.3);
        border-radius: 20px;
        padding: 7px 16px;
        font-size: 12px;
        font-weight: 600;
        white-space: nowrap;
    }

    .breadcrumb { font-size: 12.5px; color: var(--bn-grey); margin-bottom: 4px; }
    .breadcrumb b { color: var(--bn-ink); }

    /* ---- Cards ---- */
    .card {
        background: white;
        border-radius: 12px;
        padding: 22px 26px;
        box-shadow: 0 1px 2px rgba(16,24,40,0.04), 0 1px 6px rgba(16,24,40,0.04);
        border: 1px solid var(--bn-border);
        margin-bottom: 18px;
    }
    .card h3 {
        margin: 0 0 16px 0;
        color: var(--bn-ink);
        font-size: 15.5px;
        font-weight: 700;
        padding-bottom: 12px;
        border-bottom: 1px solid var(--bn-border);
        display: flex; align-items: center; gap: 8px;
    }
    .section-eyebrow {
        text-transform: uppercase;
        letter-spacing: 0.8px;
        font-size: 11px;
        font-weight: 700;
        color: var(--bn-green-dark);
        margin-bottom: 4px;
    }

    /* ---- Score gauge ---- */
    .gauge-wrap { display: flex; justify-content: center; padding: 6px 0 8px 0; }
    .gauge {
        width: 168px; height: 168px;
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        position: relative;
    }
    .gauge-inner {
        width: 128px; height: 128px;
        background: white;
        border-radius: 50%;
        display: flex; flex-direction: column; align-items: center; justify-content: center;
    }
    .gauge-value { font-size: 30px; font-weight: 800; line-height: 1; }
    .gauge-caption { font-size: 10.5px; color: var(--bn-grey); margin-top: 4px; letter-spacing: 0.3px; }

    .score-tag {
        display: block;
        margin: 14px auto 0 auto;
        width: fit-content;
        padding: 5px 16px;
        border-radius: 20px;
        font-size: 12.5px;
        font-weight: 700;
    }
    .score-sub { text-align: center; font-size: 12px; color: var(--bn-grey); margin-top: 10px; }

    /* ---- Factors ---- */
    .factor { margin-bottom: 14px; }
    .factor:last-child { margin-bottom: 0; }
    .factor-top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 5px; }
    .factor-name { font-weight: 600; color: var(--bn-ink); font-size: 13.5px; }
    .factor-pct { font-weight: 700; color: var(--bn-green-dark); font-size: 13px; }
    .factor-detail { color: var(--bn-grey); font-size: 12px; margin-top: 3px; }
    .factor-bar-bg { background: #EEF1F0; border-radius: 6px; height: 6px; overflow: hidden; }
    .factor-bar-fill { background: linear-gradient(90deg, #00854A, #00A65C); height: 100%; border-radius: 6px; }

    /* ---- Recommendation ---- */
    .reco-box {
        background: #F2F9F5;
        border-left: 4px solid var(--bn-green);
        padding: 14px 18px;
        border-radius: 8px;
        font-size: 13.5px;
        line-height: 1.65;
        color: var(--bn-ink);
        white-space: pre-line;
    }

    .placeholder-card {
        text-align: center;
        padding: 40px 20px;
        color: var(--bn-grey);
    }
    .placeholder-icon { font-size: 36px; margin-bottom: 10px; }

    /* ---- Footer ---- */
    .bn-footer {
        margin-top: 28px;
        border-top: 1px solid var(--bn-border);
        padding-top: 18px;
        font-size: 11.5px;
        color: var(--bn-grey);
        text-align: center;
        line-height: 1.7;
    }

    /* ---- Streamlit widget tweaks ---- */
    div[data-testid="stFormSubmitButton"] button {
        background-color: var(--bn-green);
        color: white;
        border-radius: 8px;
        font-weight: 700;
        padding: 0.55rem 1.8rem;
        border: none;
        width: 100%;
    }
    div[data-testid="stFormSubmitButton"] button:hover {
        background-color: var(--bn-green-dark);
        color: white;
    }
    .stTextArea textarea, .stNumberInput input, div[data-baseweb="select"] {
        border-radius: 8px !important;
    }
    label { font-size: 13px !important; font-weight: 600 !important; color: var(--bn-ink) !important; }
    section[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid var(--bn-border); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="navbar">
        <div class="navbar-left">
            <div class="navbar-logo">B</div>
            <div>
                <div class="navbar-title">Banque Démo — Espace Conseiller</div>
                <div class="navbar-sub">Plateforme interne d'analyse crédit</div>
            </div>
        </div>
        <div class="navbar-links">
            <span>Comptes</span>
            <span>Épargne</span>
            <span class="active">Crédits</span>
            <span>Assurance</span>
        </div>
    </div>
    <div class="breadcrumb">Espace Conseiller&nbsp;&nbsp;›&nbsp;&nbsp;Crédits&nbsp;&nbsp;›&nbsp;&nbsp;<b>CreditRisk Score</b></div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div>
            <h1>🏦 CreditRisk Score</h1>
            <p>Module d'aide à la décision pour l'instruction des demandes de crédit —
            estimation de la probabilité de remboursement à partir du dossier client.</p>
        </div>
        <div class="hero-pill">⚙️ Démo locale · Modèle ML interne</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("#### À propos du module")
    st.write(
        "**CreditRisk Score** estime la probabilité de remboursement réussi "
        "d'une demande de crédit à partir du profil de l'emprunteur, à l'aide "
        "d'un modèle Random Forest entraîné localement."
    )
    st.markdown("---")
    st.markdown("#### Modèle utilisé")
    st.write("Random Forest · scikit-learn")
    st.write("Entraîné sur données synthétiques")
    st.markdown("---")
    st.warning(
        "⚠️ Outil de démonstration. Les données d'entraînement sont "
        "synthétiques — ne remplace pas une analyse crédit réelle ni une "
        "décision réglementaire."
    )

col_form, col_result = st.columns([1.15, 1], gap="large")

with col_form:
    st.markdown(
        '<div class="card"><h3>📋 Dossier de demande de crédit</h3>',
        unsafe_allow_html=True,
    )
    with st.form("profile_form"):
        st.markdown('<div class="section-eyebrow">Profil emprunteur</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            anciennete_emploi_annees = st.number_input("Ancienneté professionnelle (années)", 0.0, 40.0, 5.0, 0.5)
            niveau_etude = st.selectbox("Niveau d'étude", NIVEAUX_ETUDE, index=1)
            situation_emploi = st.selectbox("Situation professionnelle", list(SITUATION_WEIGHT.keys()))
        with c2:
            revenu_mensuel_eur = st.number_input("Revenu mensuel (€)", 500.0, 15000.0, 2800.0, 100.0)
            region = st.selectbox("Région", REGIONS)

        st.markdown(
            '<div class="section-eyebrow" style="margin-top:10px;">Projet de financement</div>',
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
                <div class="placeholder-icon">📊</div>
                <div style="font-weight:600; color:#1C1F24; margin-bottom:4px;">Aucune analyse en cours</div>
                <div style="font-size:13px;">Complétez le dossier à gauche puis cliquez sur
                <b>Analyser le dossier</b> pour obtenir le score de risque.</div>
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
            color, tag_bg, tag_text = "#00854A", "#E3F5EA", "Risque faible"
        elif score >= 0.45:
            color, tag_bg, tag_text = "#B8860B", "#FBF1DA", "Risque modéré"
        else:
            color, tag_bg, tag_text = "#C5221F", "#FBE7E6", "Risque élevé"

        gauge_deg = round(score * 360)
        st.markdown(
            f"""
            <div class="card">
                <h3>🧮 Score de risque</h3>
                <div class="gauge-wrap">
                    <div class="gauge" style="background: conic-gradient({color} {gauge_deg}deg, #EAEFEC {gauge_deg}deg 360deg);">
                        <div class="gauge-inner">
                            <div class="gauge-value" style="color:{color};">{score:.0%}</div>
                            <div class="gauge-caption">REMBOURSEMENT</div>
                        </div>
                    </div>
                </div>
                <div class="score-tag" style="background:{tag_bg}; color:{color};">{tag_text}</div>
                <div class="score-sub">Probabilité estimée de remboursement réussi</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        factors_html = "".join(
            f"""
            <div class="factor">
                <div class="factor-top">
                    <span class="factor-name">{FACTOR_ICONS.get(name, "•")} {name}</span>
                    <span class="factor-pct">{weight:.0%}</span>
                </div>
                <div class="factor-bar-bg"><div class="factor-bar-fill" style="width:{weight*100:.0f}%;"></div></div>
                <div class="factor-detail">{detail}</div>
            </div>
            """
            for name, weight, detail in result["top_factors"]
        )
        st.markdown(
            f'<div class="card"><h3>🔍 Facteurs déterminants</h3>{factors_html}</div>',
            unsafe_allow_html=True,
        )

        reco_html = result["recommendation"].replace("\n", "<br>")
        st.markdown(
            f"""
            <div class="card">
                <h3>💡 Recommandation</h3>
                <div class="reco-box">{reco_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="bn-footer">
        CreditRisk Score — outil interne de démonstration, modèle entraîné sur données 100% synthétiques.<br>
        Ne constitue pas une décision de crédit. Toute décision réelle doit faire l'objet d'une validation
        par un conseiller habilité, conformément aux obligations réglementaires en vigueur.
    </div>
    """,
    unsafe_allow_html=True,
)
