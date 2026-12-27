# `app/` — API REST et interface web

## Démarrage

```bash
pip install -r app/requirements-app.txt

# Le modèle est servi séparément (Ollama recommandé pour la soutenance)
ollama serve
ollama create gabonllm -f models/Modelfile

export GABONLLM_MODEL=ollama:gabonllm
uvicorn app.api.main:app --reload --port 8000
```

- Interface : <http://localhost:8000>
- Documentation OpenAPI : <http://localhost:8000/docs>
- État du service : <http://localhost:8000/health>

## Points de terminaison

| Méthode | Chemin | Rôle |
| :--- | :--- | :--- |
| `GET` | `/health` | État du modèle et de l'index RAG, avec le détail des erreurs |
| `POST` | `/v1/chat` | Question-réponse ; `use_rag`, `response_language`, `top_k` |
| `POST` | `/v1/translate` | Traduction vers fr / en / tr, terminologie préservée |
| `GET` | `/v1/search` | Recherche documentaire brute, sans génération |
| `GET` | `/v1/species/{name}` | Fiche espèce par nom latin, vernaculaire ou identifiant |
| `GET` | `/v1/sources/{doc_id}` | Passages indexés rattachés à une source citée |
| `GET` | `/v1/stats` | Statistiques des jeux de données et de l'index |

## Variables d'environnement

| Variable | Défaut | Rôle |
| :--- | :--- | :--- |
| `GABONLLM_MODEL` | `ollama:gabonllm` | Spécification du modèle (voir `evaluation/README.md`) |
| `OLLAMA_URL` | `http://localhost:11434` | Serveur Ollama |
| `GABONLLM_CORS` | `*` | Origines autorisées, séparées par des virgules |

## Choix de conception

**Le service démarre même si le modèle ou l'index sont absents.** `/health` indique
alors précisément ce qui manque, et la recherche documentaire reste disponible sans
GPU. Un service qui refuse de démarrer ne dit pas pourquoi.

**Le connecteur d'inférence est celui de l'évaluation** (`evaluation/inference.py`) :
le même code interroge le modèle pour produire les chiffres du rapport et pour servir
la démonstration. Les deux ne peuvent donc pas diverger.

**`use_rag` est exposé à l'utilisateur.** L'interface permet de désactiver la
recherche documentaire en direct, ce qui montre au jury la différence entre une
réponse issue des seuls poids du modèle et une réponse appuyée sur des passages
cités.

**`/v1/search` existe pour le diagnostic.** Si une réponse est mauvaise, ce point de
terminaison dit si le problème vient de la recherche ou de la génération.

## Interface

`ui/index.html` est un fichier unique : HTML, CSS et JavaScript natifs, aucun npm,
aucune étape de construction. Elle offre le basculement RAG, le choix de la langue de
sortie (Français / English / Türkçe), le réglage du nombre de passages et du mode de
recherche, et un panneau latéral de sources où les marqueurs `[1]`, `[2]` de la
réponse sont cliquables et surlignent la source correspondante.

## Docker

```bash
docker compose --profile setup up indexer   # construit l'index RAG une fois
docker compose up -d                        # ollama + api
docker compose exec ollama ollama create gabonllm -f /models/Modelfile
```

L'image ne contient pas les poids du modèle : embarquer 4,5 Go de GGUF rendrait
chaque reconstruction interminable. Le modèle est servi par le conteneur `ollama`,
qui monte `./models` en lecture seule.
