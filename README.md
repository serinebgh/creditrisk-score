# 🏦 CreditRisk Score

Système de scoring de **demandes de crédit bancaire**, basé sur du machine
learning entraîné localement (scikit-learn). Projet 100% offline : aucune clé
API, aucune dépendance réseau.

> Projet de démonstration data science / ML appliqué, réalisé pour illustrer un cas
> d'usage métier concret de bout en bout : génération de données, feature engineering,
> modélisation, explicabilité, et interface utilisateur.

## Contexte

L'octroi de crédit est un cas d'usage classique en data science bancaire :
estimer la probabilité de remboursement réussi d'un emprunteur à partir de
son profil (ancienneté professionnelle, niveau d'étude, situation
professionnelle, revenu, montant demandé, qualité du dossier...).

**Les données utilisées sont entièrement synthétiques** (générées par script, voir
[Limites](#limites--avertissements)) : ce projet a une vocation de démonstration
technique, pas d'usage opérationnel en l'état.

## Méthodologie

### 1. Génération de données synthétiques (`src/generate_data.py`)

~800 demandes de crédit simulées avec des variables réalistes (ancienneté
professionnelle, niveau d'étude, type de crédit, montant emprunté, situation
professionnelle, revenu mensuel, région, description du projet). La variable
cible (`remboursement_reussi`) n'est pas tirée au hasard : elle résulte d'une
combinaison pondérée de facteurs métier plausibles (ancienneté, adéquation
profil/capacité de remboursement, stabilité professionnelle, qualité du
dossier, taux de couverture revenu/montant) passée dans une fonction
logistique, à laquelle on ajoute un bruit gaussien pour simuler
l'incertitude d'un processus de décision crédit réel.

### 2. Feature engineering (`src/features.py`)

- Nettoyage (doublons, valeurs manquantes critiques)
- Encodage one-hot des variables catégorielles (niveau d'étude, type de
  crédit, situation professionnelle, région)
- Normalisation des variables numériques (`StandardScaler`)
- 3 features dérivées :
  - `ratio_anciennete_montant` : ancienneté professionnelle rapportée au
    montant du prêt
  - `taux_endettement` : revenu annuel rapporté au montant emprunté (proxy de
    capacité de remboursement)
  - `score_solvabilite_globale` : combinaison pondérée adéquation
    profil/capacité, stabilité professionnelle et qualité du dossier

### 3. Modélisation (`src/train.py`)

Comparaison de 4 modèles par validation croisée stratifiée (5 folds) :
Logistic Regression (baseline), Random Forest, SVM (noyau RBF), Gradient Boosting.
Sélection du meilleur modèle sur l'AUC-ROC en CV, puis évaluation finale sur un
jeu de test hold-out (20%, non vu pendant l'entraînement ni la CV).

### 4. Explicabilité (`src/explain.py`)

Feature importance native du modèle retenu (Random Forest), exportée en CSV et
visualisée dans `reports/feature_importance.png`.

### 5. Interface de démonstration (`app.py`, Streamlit)

Saisie d'un profil de demande de crédit → score de réussite de remboursement
prédit, facteurs explicatifs principaux, et recommandation textuelle
**générée par des règles simples** (seuils sur le score et les variables
critiques) — aucun appel à un LLM/API.

## Résultats

Meilleur modèle retenu : **Random Forest** (sélection sur AUC-ROC en validation croisée).

| Modèle | Accuracy (CV) | Precision (CV) | Recall (CV) | F1 (CV) | AUC-ROC (CV) |
|---|---|---|---|---|---|
| Logistic Regression | 0.714 | 0.746 | 0.898 | 0.815 | 0.665 |
| **Random Forest** | **0.711** | **0.736** | **0.918** | **0.816** | **0.670** |
| SVM (RBF) | 0.717 | 0.730 | 0.947 | 0.824 | 0.615 |
| Gradient Boosting | 0.672 | 0.726 | 0.855 | 0.785 | 0.610 |

**Performance du modèle retenu sur le jeu de test hold-out (20%, non vu en CV) :**

| Métrique | Valeur |
|---|---|
| Accuracy | 0.681 |
| Precision | 0.719 |
| Recall | 0.893 |
| F1-score | 0.797 |
| AUC-ROC | 0.625 |

Variables les plus déterminantes selon le modèle (par ordre d'importance) :
score de solvabilité globale, ancienneté professionnelle, adéquation
profil/capacité de remboursement, ratio ancienneté/montant, montant du prêt.
Cette hiérarchie est cohérente avec la logique métier injectée lors de la
génération des données, ce qui valide que le pipeline de feature engineering
et le modèle captent bien le signal construit.

*(Les métriques exactes sont régénérées à chaque exécution de `src/train.py` et
sauvegardées dans `models/metrics.json`.)*

## Limites et avertissements

- **Données 100% synthétiques** : les corrélations entre variables et la cible sont
  construites par une heuristique simplifiée, pas observées sur des cas réels de
  défaut de paiement. Le modèle ne doit en aucun cas être utilisé pour une
  décision de crédit réelle sans validation sur des données terrain.
- **Biais potentiels** : la fonction de génération encode des hypothèses arbitraires
  (poids relatifs des facteurs, distributions par région/niveau d'étude) qui
  peuvent ne pas refléter la réalité du terrain et reproduire des biais implicites
  (ex. survalorisation du CDI au détriment de profils indépendants ou en
  reconversion). Un score de crédit réel est aussi soumis à des contraintes
  réglementaires fortes (non-discrimination, droit à l'explication) à respecter
  scrupuleusement.
- **AUC-ROC modeste (~0.63)** : le bruit volontairement injecté dans la génération
  limite la performance maximale atteignable — ceci reflète une incertitude réaliste
  plutôt qu'une sous-performance du pipeline ML.
- **Score de qualité du dossier** : dérivé d'une heuristique simple (longueur +
  mots-clés), pas d'une analyse sémantique réelle du texte ; un demandeur pourrait
  artificiellement gonfler ce score en insérant les mots-clés attendus.
- **Avant tout usage réel** : il faudrait (1) constituer un jeu de données réel
  annoté (historique de remboursement constaté, pas une cible simulée), (2) auditer
  les biais potentiels (région, âge, genre, type d'emploi...), (3) valider le
  modèle avec un comité risque/conformité, (4) prévoir un droit de recours humain
  systématique conformément à la réglementation (RGPD, droit au crédit).

## Pistes d'amélioration

- Remplacer l'heuristique de qualité de dossier par un vrai modèle NLP local
  (embeddings, classification de texte) entraîné sur des dossiers annotés.
- Intégrer SHAP pour une explicabilité par prédiction individuelle (waterfall plot),
  en complément de la feature importance globale.
- Recherche d'hyperparamètres (GridSearchCV/Optuna) pour affiner chaque modèle.
- Calibration des probabilités prédites (`CalibratedClassifierCV`).
- Détection et correction de biais (fairness) par sous-groupe (région, situation
  professionnelle, etc.) — essentiel dans un contexte de scoring crédit réel.
- Gestion du déséquilibre de classes plus fine (SMOTE, pondération de classes).

## Structure du projet

```
.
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
