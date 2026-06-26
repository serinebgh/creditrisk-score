# 🌾 AgriMatch Score

Système de scoring de candidatures pour la **reprise/transmission de fermes agricoles**,
basé sur du machine learning entraîné localement (scikit-learn). Projet 100% offline :
aucune clé API, aucune dépendance réseau.

> Projet de démonstration data science / ML appliqué, réalisé pour illustrer un cas
> d'usage métier concret de bout en bout : génération de données, feature engineering,
> modélisation, explicabilité, et interface utilisateur.

## Contexte

La transmission des fermes agricoles est un enjeu majeur (renouvellement des
générations, accompagnement des cédants et repreneurs). Ce projet simule un outil
d'aide à la décision qui estime la probabilité de réussite d'une candidature de
reprise à partir du profil du candidat (expérience, formation, disponibilité,
adéquation au projet, motivation, budget...).

**Les données utilisées sont entièrement synthétiques** (générées par script, voir
[Limites](#limites--avertissements)) : ce projet a une vocation de démonstration
technique, pas d'usage opérationnel en l'état.

## Méthodologie

### 1. Génération de données synthétiques (`src/generate_data.py`)

~800 candidatures simulées avec des variables réalistes (expérience, formation,
type de production visé, surface, disponibilité, budget, région, texte de
motivation). La variable cible (`transmission_reussie`) n'est pas tirée au hasard :
elle résulte d'une combinaison pondérée de facteurs métier plausibles (expérience,
adéquation formation/production, disponibilité, motivation, ratio budget/surface)
passée dans une fonction logistique, à laquelle on ajoute un bruit gaussien pour
simuler l'incertitude d'un processus de sélection réel.

### 2. Feature engineering (`src/features.py`)

- Nettoyage (doublons, valeurs manquantes critiques)
- Encodage one-hot des variables catégorielles (formation, production visée,
  disponibilité, région)
- Normalisation des variables numériques (`StandardScaler`)
- 3 features dérivées :
  - `ratio_experience_surface` : expérience rapportée à la taille du projet visé
  - `ratio_budget_surface` : budget disponible rapporté à la surface (proxy de
    viabilité financière du projet)
  - `score_adequation_globale` : combinaison pondérée adéquation formation/production,
    disponibilité et motivation

### 3. Modélisation (`src/train.py`)

Comparaison de 4 modèles par validation croisée stratifiée (5 folds) :
Logistic Regression (baseline), Random Forest, SVM (noyau RBF), Gradient Boosting.
Sélection du meilleur modèle sur l'AUC-ROC en CV, puis évaluation finale sur un
jeu de test hold-out (20%, non vu pendant l'entraînement ni la CV).

### 4. Explicabilité (`src/explain.py`)

Feature importance native du modèle retenu (Random Forest), exportée en CSV et
visualisée dans `reports/feature_importance.png`.

### 5. Interface de démonstration (`app.py`, Streamlit)

Saisie d'un profil de candidature → score prédit, facteurs explicatifs principaux,
et recommandation textuelle **générée par des règles simples** (seuils sur le score
et les variables critiques) — aucun appel à un LLM/API.

## Résultats

Meilleur modèle retenu : **Random Forest** (sélection sur AUC-ROC en validation croisée).

| Modèle | Accuracy (CV) | Precision (CV) | Recall (CV) | F1 (CV) | AUC-ROC (CV) |
|---|---|---|---|---|---|
| Logistic Regression | 0.719 | 0.748 | 0.922 | 0.826 | 0.667 |
| **Random Forest** | **0.720** | **0.748** | **0.927** | **0.828** | **0.673** |
| SVM (RBF) | 0.711 | 0.732 | 0.948 | 0.826 | 0.634 |
| Gradient Boosting | 0.698 | 0.753 | 0.873 | 0.808 | 0.660 |

**Performance du modèle retenu sur le jeu de test hold-out (20%, non vu en CV) :**

| Métrique | Valeur |
|---|---|
| Accuracy | 0.756 |
| Precision | 0.762 |
| Recall | 0.966 |
| F1-score | 0.852 |
| AUC-ROC | 0.711 |

Variables les plus déterminantes selon le modèle (par ordre d'importance) :
score d'adéquation globale, score de motivation, ratio expérience/surface,
années d'expérience, adéquation formation/production. Cette hiérarchie est
cohérente avec la logique métier injectée lors de la génération des données,
ce qui valide que le pipeline de feature engineering et le modèle captent bien
le signal construit.

*(Les métriques exactes sont régénérées à chaque exécution de `src/train.py` et
sauvegardées dans `models/metrics.json`.)*

## Limites et avertissements

- **Données 100% synthétiques** : les corrélations entre variables et la cible sont
  construites par une heuristique simplifiée, pas observées sur des cas réels de
  transmission agricole. Le modèle ne doit en aucun cas être utilisé pour une
  décision réelle sans validation sur des données terrain.
- **Biais potentiels** : la fonction de génération encode des hypothèses arbitraires
  (poids relatifs des facteurs, distributions par région/formation) qui peuvent ne
  pas refléter la réalité du terrain et reproduire des biais implicites (ex.
  survalorisation de la disponibilité immédiate au détriment de candidats en
  reconversion).
- **AUC-ROC modeste (~0.71)** : le bruit volontairement injecté dans la génération
  limite la performance maximale atteignable — ceci reflète une incertitude réaliste
  plutôt qu'une sous-performance du pipeline ML.
- **Score de motivation** : dérivé d'une heuristique simple (longueur + mots-clés),
  pas d'une analyse sémantique réelle du texte ; un candidat pourrait
  artificiellement gonfler ce score en insérant les mots-clés attendus.
- **Avant tout usage réel** : il faudrait (1) constituer un jeu de données réel
  annoté par des experts (chambres d'agriculture, SAFER...), (2) auditer les biais
  potentiels (région, genre, âge...), (3) valider le modèle avec un comité métier,
  (4) prévoir un droit de recours humain systématique.

## Pistes d'amélioration

- Remplacer l'heuristique de motivation par un vrai modèle NLP local (embeddings,
  classification de texte) entraîné sur des lettres annotées.
- Intégrer SHAP pour une explicabilité par prédiction individuelle (waterfall plot),
  en complément de la feature importance globale.
- Recherche d'hyperparamètres (GridSearchCV/Optuna) pour affiner chaque modèle.
- Calibration des probabilités prédites (`CalibratedClassifierCV`).
- Détection et correction de biais (fairness) par sous-groupe (région, genre si
  disponible).
- Gestion du déséquilibre de classes plus fine (SMOTE, pondération de classes).

## Structure du projet

```
agrimatch-score/
├── app.py                      # Interface Streamlit
├── data/
│   ├── raw/                    # Données générées (CSV)
│   └── processed/
├── models/
│   ├── best_model.joblib       # Pipeline complet (preprocessing + modèle)
│   └── metrics.json            # Métriques de comparaison des modèles
├── reports/
│   ├── feature_importance.csv
│   └── feature_importance.png
├── src/
│   ├── generate_data.py        # Génération du dataset synthétique
│   ├── features.py             # Feature engineering / preprocessing
│   ├── train.py                # Entraînement et comparaison de modèles
│   ├── explain.py               # Feature importance
│   └── predict.py              # Scoring + recommandation à base de règles
├── tests/
│   ├── test_features.py
│   └── test_predict.py
└── requirements.txt
```

## Installation et exécution

```bash
pip install -r requirements.txt

# 1. Générer les données synthétiques
python -m src.generate_data

# 2. Entraîner et comparer les modèles
python -m src.train

# 3. Calculer l'explicabilité (feature importance)
python -m src.explain

# 4. Lancer l'interface de démonstration
streamlit run app.py

# Tests unitaires
pytest tests/ -v
```

Tout fonctionne entièrement en local après `pip install`, sans clé API ni connexion
réseau requise.

## Stack technique

Python · pandas · scikit-learn · matplotlib · Streamlit · joblib · pytest
