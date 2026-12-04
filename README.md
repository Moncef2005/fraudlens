# FraudLens AI

[![tests](https://github.com/Moncef2005/fraudlens/actions/workflows/tests.yml/badge.svg)](https://github.com/Moncef2005/fraudlens/actions/workflows/tests.yml)

Détection de fraude financière en temps réel sur le jeu de données PaySim : chaque transaction reçoit un **score de risque de 0 à 100**, une **alerte** est créée quand le risque est élevé, et un analyste la traite dans un tableau de bord. Le modèle est intégré dans une vraie plateforme (API, base de données, flux de messages, connexion, conteneurs, suivi des modèles, surveillance de la dérive, tests automatiques).

> Un score élevé n'est pas une preuve de fraude : c'est une aide à la décision. Les données sont simulées.

## Architecture

```mermaid
flowchart LR
    subgraph Entrees["Entrées"]
        SIM["Simulateur de transactions"]
        PROD["Producteur Kafka"]
    end
    KAFKA[("Kafka<br/>transactions, prédictions, alertes")]
    CONS["Consommateur Kafka"]
    subgraph Plateforme["Plateforme Docker Compose"]
        API["API FastAPI<br/>moteur de score"]
        DB[("PostgreSQL")]
        REDIS[("Redis<br/>cache des métriques")]
        DASH["Dashboard Streamlit<br/>7 onglets"]
        MLF["MLflow<br/>suivi et registre"]
    end
    TRAIN["Entraînement<br/>scripts + DVC"]
    MODELS["models_store<br/>modèles sauvegardés"]
    PROD --> KAFKA --> CONS -->|POST /predict| API
    SIM -->|écrit directement| DB
    API <--> DB
    API <--> REDIS
    DASH -->|alertes, connexion| API
    TRAIN --> MODELS --> API
    TRAIN -->|runs et modèles| MLF
```

**Parcours d'une transaction :** elle arrive (simulateur ou Kafka) → l'API la valide → les 28 variables sont calculées avec l'historique des comptes → le moteur de score fusionne le modèle supervisé, trois détecteurs d'anomalies et des indicateurs de comportement → le résultat est enregistré dans PostgreSQL → une alerte est créée si le niveau est Élevé → un analyste la traite dans le dashboard.

## Outils utilisés

| Domaine | Outils |
| --- | --- |
| Données et modèles | pandas, scikit-learn, XGBoost, LightGBM, SHAP |
| Plateforme | FastAPI, SQLAlchemy, PostgreSQL, Redis, Kafka |
| Tableau de bord | Streamlit |
| MLOps | MLflow, DVC, surveillance de dérive (PSI, KS), test de charge |
| Qualité | pytest, GitHub Actions |
| Déploiement | Docker, Docker Compose |

## Les modèles

- **Supervisés** (comparés sur la validation) : régression logistique, arbre de décision, forêt aléatoire, XGBoost, LightGBM. La régression logistique est le modèle retenu pour la plateforme.
- **Déséquilibre des classes** : aucune méthode, poids de classes, sous-échantillonnage, sur-échantillonnage, SMOTE.
- **Anomalies** : Isolation Forest, Local Outlier Factor, autoencodeur.
- **Graphe** : indicateurs de graphe et modèles à un saut de type GraphSAGE et GCN.
- **Explicabilité** : valeurs SHAP.
- **Score combiné** : moyenne pondérée des trois sources, calibration de Platt, niveaux Faible, Modéré et Élevé.

Protocole sans fuite : découpage dans l'ordre du temps (train, validation, test), variables calculées uniquement avec le passé, seuils choisis sur la validation, test utilisé une seule fois.

## Démarrage rapide (Windows, PowerShell)

### 1. Environnement Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-api.txt -r requirements-dashboard.txt pytest httpx
```

### 2. Chaîne de calcul (une seule fois, avec le fichier PaySim dans `data/raw/paysim`)

```powershell
python -m fraudlens.data.prepare
python -m fraudlens.features.build
python -m fraudlens.models.train
python -m fraudlens.anomaly.detect
python -m fraudlens.scoring.fit_scoring
python -m fraudlens.dashboard.prepare_data
```

### 3. Plateforme complète dans Docker

Crée un fichier `.env` à partir du modèle `.env.example` (mot de passe administrateur, clé d'API, secret JWT, version de MLflow). Ce fichier ne doit jamais être envoyé sur GitHub.

```powershell
docker compose up --build -d
docker compose ps
```

| Service | Adresse |
| --- | --- |
| API | http://localhost:8000 (santé : `/health`) |
| Dashboard | http://localhost:8501 |
| MLflow | http://localhost:5000 |
| PostgreSQL | localhost:5433 |

### 4. Alimenter la plateforme

```powershell
$env:DATABASE_URL = "postgresql+psycopg2://fraudlens:fraudlens@localhost:5433/fraudlens"
python -m fraudlens.streaming.simulator --limit 2000
Remove-Item Env:DATABASE_URL
```

L'option `--reset` vide les tables, y compris les comptes. Pour créer un compte analyste : `python -m fraudlens.api.create_user nom --role analyst` (avec la même variable `DATABASE_URL`).

### 5. Suivi des modèles, coût métier, dérive

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python -m fraudlens.mlops.track_runs
Remove-Item Env:MLFLOW_TRACKING_URI
python -m fraudlens.evaluation.business_cost --review-cost 5
python -m fraudlens.monitoring.drift
```

### 6. Tests

```powershell
python -m pytest -q
```

Un fichier `tests/conftest.py` neutralise les variables d'environnement de la plateforme, pour que les résultats des tests ne dépendent pas du terminal.

## Structure du projet

| Dossier | Contenu |
| --- | --- |
| `src/fraudlens/data` | Préparation et découpage temporel |
| `src/fraudlens/features` | Les 28 variables, sans fuite |
| `src/fraudlens/models` | Modèles supervisés, déséquilibre, métriques |
| `src/fraudlens/anomaly` | Détection d'anomalies |
| `src/fraudlens/graph` | Indicateurs de graphe et modèles à un saut |
| `src/fraudlens/explain` | Explications SHAP |
| `src/fraudlens/scoring` | Moteur de score de risque 0 à 100 |
| `src/fraudlens/api` | API, base de données, alertes, connexion, cache |
| `src/fraudlens/streaming` | Simulateur, Kafka, test de charge |
| `src/fraudlens/dashboard` | Tableau de bord Streamlit |
| `src/fraudlens/mlops` et `monitoring` | Suivi MLflow, dérive |
| `src/fraudlens/evaluation` | Coût métier |
| `tests` | Tests automatiques |

## Limites connues

- Données simulées (PaySim) : la méthode est démontrée, pas la performance en production.
- Graphe limité à un saut, sans PyTorch Geometric.
- Le réentraînement automatique sur dérive n'est pas implémenté.
- Seul l'onglet « Temps réel » du dashboard passe par l'API et demande une connexion.
- Kafka tourne sur un seul nœud, pour la démonstration.
