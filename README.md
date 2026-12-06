# ARGOS — Adaptive Learning Path Service

ARGOS est un service d’apprentissage adaptatif réactif basé sur une orchestration multi-agents (LangGraph), un retrieval GraphRAG sur Neo4j, et une estimation de maîtrise par Bayesian Knowledge Tracing (BKT).

## Description

Le service personnalise un parcours d’apprentissage en :
- sélectionnant un concept prioritaire faible pour l’apprenant ;
- récupérant un contexte pédagogique ciblé depuis le graphe de connaissances (concepts, prérequis, exercices, ressources) ;
- générant une explication et une question de vérification ;
- évaluant la réponse de l’apprenant ;
- mettant à jour la probabilité de maîtrise (BKT) et en décidant du prochain cycle.

## Fonctionnement

### 1) Orchestration (LangGraph)
Le workflow est défini dans `src/graph/learning_graph.py` avec 4 agents + une étape d’interaction :

`START -> planner -> tutor -> recommender -> learner_interaction -> evaluator -> (route)`

- **Planner** (`src/agents/planner_agent.py`) : choisit le concept/priorité et les exercices candidats à partir du contexte apprenant.
- **Tutor** (`src/agents/tutor_agent.py`) : produit une explication et une question de vérification à partir du contexte GraphRAG.
- **Recommender** (`src/agents/recommender_agent.py`) : recommande des exercices pertinents (max. 2).
- **Learner interaction** (`interrupt`) : pause le graphe et attend la réponse utilisateur.
- **Evaluator** (`src/agents/evaluator_agent.py`) : évalue la réponse, applique les règles pédagogiques/guardrails, met à jour BKT, puis décide :
  - `continue` -> `sync_learner_context` -> `planner` (nouveau cycle)
  - `ask_learner` -> `learner_interaction`
  - `end` -> fin de session

### 2) GraphRAG (Neo4j)
- `src/retrieval/graphrag_retriever.py` exécute des requêtes Cypher paramétrées pour récupérer les concepts faibles et leur contexte (prérequis, concepts liés, cours, ressources, problèmes).
- `src/retrieval/context_builder.py` transforme les résultats en contexte structuré pour les agents.

### 3) BKT (maîtrise apprenant)
- `src/learner_model/bkt_updater.py` calcule la mise à jour de maîtrise (`P(L)`, posterior, transition d’apprentissage).
- Les paramètres globaux/paramétrage de politique sont centralisés dans `src/core/exception_policy.py` et `src/core/learning_policy.py`.
- L’état long terme (maîtrise) est persisté côté graphe (Neo4j) ; l’état court terme de session est géré par LangGraph/checkpointer.

### 4) API réactive (FastAPI)
Point d’entrée : `src/api/main.py`

Endpoints principaux :
- `GET /health` : état du service
- `POST /api/v1/learning-sessions` : crée une session et retourne la première question
- `POST /api/v1/learning-sessions/{session_id}/responses` : soumet une réponse et poursuit le workflow
- `GET /api/v1/learning-sessions/{session_id}` : récupère l’état/session
- `DELETE /api/v1/learning-sessions/{session_id}` : supprime/termine la session
- `POST /api/v1/events` : ingestion d’événements réactifs (idempotence/validation)

### 5) LLM & fallback
- `src/llm/fallback_client.py` construit un client LLM avec fallback automatique entre providers.
- Ordre par défaut : `groq,openrouter` (configurable via `LLM_PROVIDERS`).
- Providers disponibles dans le code : Groq, OpenRouter, NIM, Mock.

## Structure du projet

```text
src/
  agents/          # Planner, Tutor, Recommender, Evaluator
  api/             # FastAPI (sessions, responses, events)
  bkt/             # Script de calibration BKT (offline)
  core/            # Politiques d’apprentissage / cas exceptionnels
  graph/           # Workflow LangGraph
  llm/             # Clients LLM + fallback
  learner_model/   # Mise à jour BKT + persistance/état apprenant
  persistence/     # Checkpointer PostgreSQL
  reactive/        # Event store/router/schemas
  retrieval/       # GraphRAG retriever + context builder + RefD
  services/        # Traduction / localisation des réponses
  state/           # LearningState
test/              # Tests unitaires, intégration, API, E2E/évaluation
```

## Prérequis

- Python 3.11+
- Neo4j (graphe de connaissances + états apprenant)
- PostgreSQL (checkpoints / stockage événements selon configuration)
- Clés API LLM (au moins Groq ou OpenRouter)

## Configuration

Créer un fichier `.env` à la racine (ne pas committer de secrets). Variables typiques :

```env
# Neo4j
NEO4J_URI=
NEO4J_USER=
NEO4J_PASSWORD=
NEO4J_DATABASE=

# PostgreSQL (checkpoints/events)
POSTGRES_URI=

# LLM
LLM_PROVIDERS=groq,openrouter
GROQ_API_KEY=
GROQ_MODEL=
GROQ_BASE_URL=
OPENROUTER_API_KEY=
OPENROUTER_MODEL=
OPENROUTER_FALLBACK_MODEL=
OPENROUTER_BASE_URL=

# Traduction (optionnel)
DEEPL_API_KEY=
```

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Lancer l’API

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Pour des tests ciblés (sans dépendances externes inutiles) :

```powershell
.\.venv\Scripts\python.exe -m pytest -q test/test_llm_fallback.py test/test_api_unavailable_llm.py test/api/test_events.py
```