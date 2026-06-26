"""Génère un jeu de données synthétique de candidatures de reprise de fermes agricoles.

La cible n'est pas du bruit : elle est construite à partir d'une combinaison
pondérée de facteurs métier plausibles (expérience, adéquation formation/
production, disponibilité, motivation, budget vs surface) à laquelle on
ajoute un bruit logistique pour simuler l'incertitude réelle d'un processus
de sélection humain.
"""
import numpy as np
import pandas as pd

RNG_SEED = 42

REGIONS = [
    "Bretagne", "Nouvelle-Aquitaine", "Occitanie", "Auvergne-Rhône-Alpes",
    "Pays de la Loire", "Normandie", "Bourgogne-Franche-Comté", "Grand Est",
]

FORMATIONS = ["aucune", "BTSA", "Master", "Ingénieur agro"]
FORMATION_WEIGHT = {"aucune": 0.0, "BTSA": 0.5, "Master": 0.7, "Ingénieur agro": 0.9}

PRODUCTIONS = ["élevage", "bio", "polyculture", "viticulture", "maraîchage"]

DISPONIBILITES = ["immédiate", "sous 6 mois", "sous 1 an", "différée"]
DISPO_WEIGHT = {"immédiate": 1.0, "sous 6 mois": 0.7, "sous 1 an": 0.4, "différée": 0.1}

# mots-clés métier utilisés pour simuler un score de motivation extrait d'une
# lettre de motivation (heuristique : présence de mots-clés + longueur du texte)
KEYWORDS = [
    "transmission", "exploitation", "autonomie", "durable", "filière",
    "circuits courts", "investissement", "passion", "terroir", "agroécologie",
]

MOTIVATION_TEMPLATES = [
    "Je souhaite m'investir durablement dans une exploitation à taille humaine, "
    "en valorisant les circuits courts et une agriculture durable.",
    "Passionné par le métier depuis l'enfance, je veux reprendre une ferme et "
    "développer un projet d'agroécologie viable sur le long terme.",
    "Mon projet de transmission vise une autonomie technique et financière, "
    "avec un investissement progressif dans la filière locale.",
    "Je cherche simplement une exploitation disponible rapidement.",
    "Sans expérience particulière, je m'intéresse à l'agriculture comme reconversion.",
]


def _motivation_score(text: str) -> float:
    """Heuristique simple : longueur normalisée + densité de mots-clés métier."""
    length_score = min(len(text) / 250.0, 1.0)
    kw_hits = sum(1 for kw in KEYWORDS if kw in text.lower())
    kw_score = min(kw_hits / 4.0, 1.0)
    return round(0.4 * length_score + 0.6 * kw_score, 3)


def _production_fit(formation: str, production: str, rng: np.random.Generator) -> float:
    """Adéquation simulée entre la formation suivie et la production visée."""
    base = FORMATION_WEIGHT[formation]
    bonus = {
        "bio": 0.1 if formation in ("Master", "Ingénieur agro") else 0.0,
        "élevage": 0.1 if formation == "BTSA" else 0.0,
    }.get(production, 0.0)
    noise = rng.normal(0, 0.05)
    return float(np.clip(base + bonus + noise, 0, 1))


def generate_dataset(n_samples: int = 800, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    experience_annees = rng.gamma(shape=2.0, scale=4.0, size=n_samples).round(1)
    experience_annees = np.clip(experience_annees, 0, 35)

    formation = rng.choice(FORMATIONS, size=n_samples, p=[0.25, 0.4, 0.25, 0.1])
    production_visee = rng.choice(PRODUCTIONS, size=n_samples, p=[0.3, 0.25, 0.25, 0.1, 0.1])
    disponibilite = rng.choice(DISPONIBILITES, size=n_samples, p=[0.35, 0.25, 0.2, 0.2])
    region = rng.choice(REGIONS, size=n_samples)

    surface_visee_ha = np.clip(rng.gamma(shape=2.5, scale=20.0, size=n_samples), 2, 250).round(1)
    budget_disponible_keur = np.clip(
        rng.normal(loc=150, scale=90, size=n_samples), 5, 800
    ).round(1)

    motivation_text_idx = rng.integers(0, len(MOTIVATION_TEMPLATES), size=n_samples)
    motivation_texte = [MOTIVATION_TEMPLATES[i] for i in motivation_text_idx]
    motivation_score = np.array([_motivation_score(t) for t in motivation_texte])
    # un peu de variation individuelle autour du template
    motivation_score = np.clip(motivation_score + rng.normal(0, 0.08, size=n_samples), 0, 1)

    adequation_production = np.array(
        [_production_fit(f, p, rng) for f, p in zip(formation, production_visee)]
    )

    df = pd.DataFrame({
        "experience_annees": experience_annees,
        "formation": formation,
        "production_visee": production_visee,
        "surface_visee_ha": surface_visee_ha,
        "disponibilite": disponibilite,
        "budget_disponible_keur": budget_disponible_keur,
        "region": region,
        "motivation_texte": motivation_texte,
        "motivation_score": motivation_score.round(3),
        "adequation_production": adequation_production.round(3),
    })

    # --- construction de la cible avec vraies corrélations métier ---
    exp_norm = np.clip(df["experience_annees"] / 20.0, 0, 1.3)
    dispo_w = df["disponibilite"].map(DISPO_WEIGHT).to_numpy()
    formation_w = df["formation"].map(FORMATION_WEIGHT).to_numpy()
    budget_ratio = np.clip(
        df["budget_disponible_keur"] / (df["surface_visee_ha"] * 4.0 + 1), 0, 2
    ) / 2.0

    logit = (
        -1.8
        + 1.6 * exp_norm
        + 1.3 * df["adequation_production"].to_numpy()
        + 1.1 * dispo_w
        + 0.9 * df["motivation_score"].to_numpy()
        + 0.7 * formation_w
        + 0.6 * budget_ratio
    )
    rng_noise = rng.normal(0, 0.6, size=n_samples)
    proba = 1 / (1 + np.exp(-(logit + rng_noise)))

    df["score_reussite"] = proba.round(4)
    df["transmission_reussie"] = (rng.random(n_samples) < proba).astype(int)

    return df


def main():
    df = generate_dataset()
    out_path = "data/raw/candidatures_fermes.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Dataset généré : {len(df)} lignes -> {out_path}")
    print(df["transmission_reussie"].value_counts(normalize=True))


if __name__ == "__main__":
    main()
