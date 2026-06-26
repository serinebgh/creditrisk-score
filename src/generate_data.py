"""Génère un jeu de données synthétique de demandes de crédit bancaire.

La cible n'est pas du bruit : elle est construite à partir d'une combinaison
pondérée de facteurs métier plausibles (ancienneté emploi, stabilité de la
situation professionnelle, taux d'endettement, qualité du dossier) à laquelle
on ajoute un bruit logistique pour simuler l'incertitude réelle d'un processus
de décision crédit.
"""
import numpy as np
import pandas as pd

RNG_SEED = 42

REGIONS = [
    "Ile-de-France", "Nouvelle-Aquitaine", "Occitanie", "Auvergne-Rhône-Alpes",
    "Pays de la Loire", "Normandie", "Bourgogne-Franche-Comté", "Grand Est",
]

NIVEAUX_ETUDE = ["aucun", "bac", "bac+3", "bac+5"]
ETUDE_WEIGHT = {"aucun": 0.0, "bac": 0.4, "bac+3": 0.7, "bac+5": 0.9}

TYPES_CREDIT = ["immobilier", "auto", "consommation", "travaux", "professionnel"]

SITUATIONS_EMPLOI = ["CDI", "indépendant", "CDD", "sans emploi"]
SITUATION_WEIGHT = {"CDI": 1.0, "indépendant": 0.6, "CDD": 0.4, "sans emploi": 0.1}

# mots-clés utilisés pour simuler un score de qualité du dossier extrait d'une
# description du projet de financement (heuristique : présence de mots-clés + longueur)
KEYWORDS = [
    "stable", "investissement", "épargne", "remboursement", "projet",
    "apport", "garantie", "revenus réguliers", "patrimoine", "prévoyance",
]

DOSSIER_TEMPLATES = [
    "Mon projet est financièrement solide, avec un apport personnel et des "
    "revenus réguliers permettant un remboursement stable sur la durée.",
    "Je dispose d'une épargne de précaution et souhaite investir dans ce "
    "projet en garantissant un remboursement sans risque pour ma situation.",
    "Mon dossier s'appuie sur un patrimoine existant et une prévoyance "
    "financière solide, gage de stabilité pour ce nouveau crédit.",
    "Je souhaite simplement obtenir ce financement rapidement.",
    "Sans historique bancaire particulier, je sollicite ce crédit pour un projet personnel.",
]


def _qualite_dossier_score(text: str) -> float:
    """Heuristique simple : longueur normalisée + densité de mots-clés financiers."""
    length_score = min(len(text) / 250.0, 1.0)
    kw_hits = sum(1 for kw in KEYWORDS if kw in text.lower())
    kw_score = min(kw_hits / 4.0, 1.0)
    return round(0.4 * length_score + 0.6 * kw_score, 3)


def _adequation_revenu_credit(niveau_etude: str, situation_emploi: str, rng: np.random.Generator) -> float:
    """Adéquation simulée entre le profil socio-professionnel et la solvabilité attendue."""
    base = ETUDE_WEIGHT[niveau_etude]
    bonus = {
        "CDI": 0.1 if niveau_etude in ("bac+3", "bac+5") else 0.0,
        "indépendant": 0.1 if niveau_etude == "bac+5" else 0.0,
    }.get(situation_emploi, 0.0)
    noise = rng.normal(0, 0.05)
    return float(np.clip(base + bonus + noise, 0, 1))


def generate_dataset(n_samples: int = 800, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    anciennete_emploi_annees = rng.gamma(shape=2.0, scale=4.0, size=n_samples).round(1)
    anciennete_emploi_annees = np.clip(anciennete_emploi_annees, 0, 35)

    niveau_etude = rng.choice(NIVEAUX_ETUDE, size=n_samples, p=[0.25, 0.4, 0.25, 0.1])
    type_credit = rng.choice(TYPES_CREDIT, size=n_samples, p=[0.3, 0.25, 0.25, 0.1, 0.1])
    situation_emploi = rng.choice(SITUATIONS_EMPLOI, size=n_samples, p=[0.35, 0.25, 0.2, 0.2])
    region = rng.choice(REGIONS, size=n_samples)

    montant_pret_keur = np.clip(rng.gamma(shape=2.5, scale=20.0, size=n_samples), 2, 250).round(1)
    revenu_mensuel_eur = np.clip(
        rng.normal(loc=2800, scale=1400, size=n_samples), 800, 12000
    ).round(0)

    dossier_text_idx = rng.integers(0, len(DOSSIER_TEMPLATES), size=n_samples)
    objet_pret_texte = [DOSSIER_TEMPLATES[i] for i in dossier_text_idx]
    qualite_dossier_score = np.array([_qualite_dossier_score(t) for t in objet_pret_texte])
    # un peu de variation individuelle autour du template
    qualite_dossier_score = np.clip(qualite_dossier_score + rng.normal(0, 0.08, size=n_samples), 0, 1)

    adequation_revenu_credit = np.array(
        [_adequation_revenu_credit(e, s, rng) for e, s in zip(niveau_etude, situation_emploi)]
    )

    df = pd.DataFrame({
        "anciennete_emploi_annees": anciennete_emploi_annees,
        "niveau_etude": niveau_etude,
        "type_credit": type_credit,
        "montant_pret_keur": montant_pret_keur,
        "situation_emploi": situation_emploi,
        "revenu_mensuel_eur": revenu_mensuel_eur,
        "region": region,
        "objet_pret_texte": objet_pret_texte,
        "qualite_dossier_score": qualite_dossier_score.round(3),
        "adequation_revenu_credit": adequation_revenu_credit.round(3),
    })

    # --- construction de la cible avec vraies corrélations métier ---
    anciennete_norm = np.clip(df["anciennete_emploi_annees"] / 20.0, 0, 1.3)
    situation_w = df["situation_emploi"].map(SITUATION_WEIGHT).to_numpy()
    etude_w = df["niveau_etude"].map(ETUDE_WEIGHT).to_numpy()
    # taux de couverture du prêt par les revenus annuels (proxy de capacité de remboursement)
    capacite_remboursement = np.clip(
        (df["revenu_mensuel_eur"] * 12) / (df["montant_pret_keur"] * 1000 + 1), 0, 2
    ) / 2.0

    logit = (
        -1.8
        + 1.6 * anciennete_norm
        + 1.3 * df["adequation_revenu_credit"].to_numpy()
        + 1.1 * situation_w
        + 0.9 * df["qualite_dossier_score"].to_numpy()
        + 0.7 * etude_w
        + 0.6 * capacite_remboursement
    )
    rng_noise = rng.normal(0, 0.6, size=n_samples)
    proba = 1 / (1 + np.exp(-(logit + rng_noise)))

    df["probabilite_remboursement"] = proba.round(4)
    df["remboursement_reussi"] = (rng.random(n_samples) < proba).astype(int)

    return df


def main():
    df = generate_dataset()
    out_path = "data/raw/demandes_credit.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Dataset généré : {len(df)} lignes -> {out_path}")
    print(df["remboursement_reussi"].value_counts(normalize=True))


if __name__ == "__main__":
    main()
