# `rag/` — Recherche documentaire hybride

## Mise en route

```bash
pip install -r rag/requirements-rag.txt
python rag/build_index.py                 # ChromaDB + BM25 (~10 min, 2,2 Go téléchargés)
python rag/retriever.py --query "Que prévoit le Code forestier sur les concessions ?"
```

Sans aucune dépendance, pour vérifier la chaîne :

```bash
python rag/build_index.py --dry-run       # BM25 seul, bibliothèque standard uniquement
python rag/retriever.py --self-test
```

## Contenu de l'index

| Source | Unité indexée | Passages |
| :--- | :--- | ---: |
| `all_laws.json` | un article de loi | 5 280 |
| `all_species.json` | une fiche espèce (fr + en) | 242 |
| `datasets/rag_chunks.jsonl` | un passage documentaire | 8 323 |
| `data/final/train.jsonl` | segment redécoupé (`--with-corpus`) | optionnel |
| **Total** | | **13 845** |

Les lois sont indexées **par article** et non par loi : c'est la plus petite unité
juridique citable, et c'est le niveau auquel la référence est présentée à
l'utilisateur.

## Pourquoi hybride

La recherche dense seule échoue sur les requêtes exactes, qui sont les plus
fréquentes dans ce domaine — « Article 42 », « SL.UEM.TOTL.ZS », « Loxodonta
cyclotis » : un numéro d'article n'a pas de signature sémantique distinctive, un code
d'indicateur est opaque pour un modèle d'embedding, un binôme latin rare est souvent
hors vocabulaire.

BM25 seul échoue dès que la question est reformulée, et surtout dès qu'elle change de
langue : une question turque ne partage aucun mot avec un article de loi français.

Les deux classements sont donc fusionnés par **Reciprocal Rank Fusion** (`K = 60`).
RRF combine des *rangs* et non des *scores* : les scores dense (cosinus, borné) et
BM25 (non borné) ne sont pas comparables, et les normaliser introduirait un biais
dépendant du lot de résultats.

## Modèle d'embedding

Par défaut `BAAI/bge-m3`, qui place le français, l'anglais et le turc dans le même
espace vectoriel. C'est le point clé de l'architecture multilingue : les documents
sources sont presque tous en français alors que les questions peuvent arriver dans
les trois langues.

Repli plus léger si la RAM est limitée :

```bash
python rag/build_index.py --embedding-model intfloat/multilingual-e5-base
```

Les préfixes `query:` / `passage:` de la famille E5 sont appliqués automatiquement.

## Utilisation programmatique

```python
from retriever import HybridRetriever

r = HybridRetriever()
passages = r.search("What is the IUCN status of the mandrill?", k=5)
prompt = HybridRetriever.build_prompt("What is the IUCN status of the mandrill?",
                                      passages, response_language="en")
```

`build_prompt()` impose au modèle de citer ses sources par `[1]`, `[2]`…, de ne pas
extrapoler au-delà des extraits, et de citer les textes de loi dans leur langue
d'origine même lorsqu'il répond dans une autre langue.
