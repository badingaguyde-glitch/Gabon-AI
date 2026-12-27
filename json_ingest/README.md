# 📥 `json_ingest/` — Ajout Automatique de Documents JSON dans le RAG (`GabonLLM`)

Ce dossier permet d'enrichir à tout moment la base de connaissances RAG (**ChromaDB + Index Lexical BM25**) avec de nouvelles informations concrètes sur le Gabon, automatiquement rangées dans leur catégorie officielle.

---

## 🚀 Utilisation en 2 étapes

1. **Déposez vos fichiers `.json` (ou `.jsonl`)** dans :
   - `json_ingest/documents/` *(en vrac à la racine, en précisant `"category"` dans le JSON)*, **OU**
   - Directement dans le sous-dossier de la catégorie souhaitée : `json_ingest/documents/<categorie>/mon_document.json` *(dans ce cas, même plus besoin d'écrire `"category"` dans le JSON !)*
2. **Lancez la commande unique depuis la racine du projet** :
   ```powershell
   python json_ingest/add_to_rag.py
   ```

> **Zéro doublon & Mise à jour intelligente** :
> - Les fichiers déjà indexés et non modifiés sont automatiquement ignorés (`0` doublon).
> - Si vous modifiez un fichier `.json` existant (ou le supprimez de `documents/`) et relancez `python json_ingest/add_to_rag.py`, ChromaDB et l'index BM25 se mettent automatiquement à jour !

---

## 🗂️ Les 17 Catégories Officielles Disponibles

Vous pouvez afficher à tout moment l'état exact des compteurs par catégorie avec :
```powershell
python json_ingest/add_to_rag.py --list-categories
```

| Code `category` (ou nom du sous-dossier) | Intitulé officiel dans le RAG |
| :--- | :--- |
| `droit` | Droit et justice (Lois, codes, décrets, articles) |
| `biodiversite` | Biodiversité, faune et flore (Espèces, UICN, CITES) |
| `environnement` | Environnement et climat (Forêts, parcs ANPN, carbone) |
| `economie` | Économie et finances (PIB, budget, FCFA, commerce) |
| `sante` | Santé (EDSG-III, épidémiologie, hôpitaux) |
| `social` | Société, travail et protection sociale |
| `demographie` | Démographie et population (RGPL, fécondité, villes) |
| `education` | Éducation (Écoles, universités, alphabétisation) |
| `administration` | Administration et services publics |
| `energie_mines` | Énergie, mines et hydrocarbures (Pétrole, manganèse) |
| `infrastructures_transport` | Infrastructures, transport et télécommunications |
| `agriculture` | Agriculture, pêche et alimentation |
| `histoire` | Histoire, personnalités et politique |
| `culture_tourisme` | Culture, langues et tourisme (Byeri, Bwiti, Mvett...) |
| `securite` | Sécurité et défense |
| `geographie` | Géographie et localisation (Provinces, fleuves, relief) |
| `general` | Connaissances générales sur le Gabon |

---

## 📝 Formats JSON acceptés (Ultra-souples)

Voir le modèle complet dans [`exemples/modele_ajout_gabon.json`](exemples/modele_ajout_gabon.json). Le script accepte :

### 1. Une liste d'entrées (même de catégories différentes !)
```json
[
  {
    "category": "droit",
    "title": "Loi Forestière — Transformation locale du bois",
    "article": "Disposition clé",
    "year": 2025,
    "source": "Journal Officiel de la République Gabonaise",
    "text": "Toute grume exploitée sur le territoire national est soumise à l'obligation de transformation locale..."
  },
  {
    "category": "economie",
    "title": "Production de Manganèse à Moanda",
    "year": 2025,
    "source": "Ministère des Mines",
    "text": "Le Gabon figure parmi les tout premiers producteurs mondiaux de manganèse à haute teneur..."
  }
]
```

### 2. Un objet unique
```json
{
  "category": "biodiversite",
  "title": "Observation Mandrillus sphinx — Parc de la Lopé",
  "text": "Les plus grands groupes connus de mandrills (Mandrillus sphinx, statut UICN Vulnérable) dépassent 800 individus dans le Parc National de la Lopé."
}
```

### 3. Un dictionnaire groupé par catégories
```json
{
  "sante": [
    { "title": "...", "text": "..." }
  ],
  "education": [
    { "title": "...", "text": "..." }
  ]
}
```
