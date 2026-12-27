---
name: "GabonLLM — Système de Design Institutionnel de la République Gabonaise (Armoiries & Panthère Noire)"
description: "Identité visuelle souveraine inspirée des institutions de la République Gabonaise (Présidence, Journal Officiel, Agence Nationale des Parcs Nationaux), articulée autour des Armoiries officielles de 1963 (Louis Mühlemann) et de la Panthère Noire (Sable obsidienne), mariée à un parchemin républicain ivoire chaud et aux émaux héraldiques officiels (Sinople, Or, Azur) — sans aucun violet ni artifice générique."
analyzedBy: "Adapted from getdesign.md Anthropic Editorial System + Official Heraldry of the Gabonese Republic (1963)"
license: "CC-BY 4.0 / Public Domain Official Heraldry of Gabon"

colors:
  panther-obsidian: "#101311"
  panther-charcoal: "#1a1f1c"
  panther-border: "#2c332e"
  primary-sinople: "#0d5237"
  primary-sinople-hover: "#093d29"
  flag-green: "#009e60"
  flag-gold: "#fcd116"
  flag-blue: "#3a75c4"
  heraldic-gold: "#c8961e"
  heraldic-gold-ink: "#8a6206"
  heraldic-gold-soft: "#f7f0dc"
  heraldic-azur: "#1f5aa6"
  heraldic-azur-soft: "#e9f0f9"
  sinople-soft: "#e5f1ec"
  canvas: "#faf8f2"
  surface-1: "#f2efe6"
  surface-2: "#e7e3d6"
  surface-3: "#dad5c5"
  ink: "#131614"
  ink-muted: "#525753"
  ink-subtle: "#737874"
  on-dark: "#f7f5ee"
  on-dark-muted: "#c2c5be"
  hairline: "#d6d1c2"
  hairline-strong: "#bab4a2"
  semantic-success: "#0d6842"
  semantic-warning: "#946608"
  semantic-danger: "#a62424"

typography:
  display-serif:
    fontFamily: "'Source Serif 4', Georgia, 'Times New Roman', serif"
    fontSize: "32px"
    fontWeight: 700
    lineHeight: "1.18"
    letterSpacing: "-0.02em"
  heading-md:
    fontFamily: "'Source Serif 4', Georgia, 'Times New Roman', serif"
    fontSize: "21px"
    fontWeight: 600
    lineHeight: "1.28"
    letterSpacing: "-0.01em"
  motto-caps:
    fontFamily: "'Plus Jakarta Sans', system-ui, -apple-system, sans-serif"
    fontSize: "11.5px"
    fontWeight: 700
    lineHeight: "1.3"
    letterSpacing: "0.14em"
  title-sm:
    fontFamily: "'Plus Jakarta Sans', system-ui, -apple-system, sans-serif"
    fontSize: "15px"
    fontWeight: 600
    lineHeight: "1.4"
  body:
    fontFamily: "'Plus Jakarta Sans', system-ui, -apple-system, sans-serif"
    fontSize: "15.5px"
    fontWeight: 400
    lineHeight: "1.62"
  caption:
    fontFamily: "'Plus Jakarta Sans', system-ui, -apple-system, sans-serif"
    fontSize: "13px"
    fontWeight: 500
    lineHeight: "1.45"
  mono:
    fontFamily: "'JetBrains Mono', Consolas, monospace"
    fontSize: "12.5px"
    fontWeight: 500
    lineHeight: "1.5"

radii:
  xs: "4px"
  sm: "8px"
  md: "10px"
  lg: "14px"
  pill: "9999px"

spacing:
  xs: "8px"
  sm: "12px"
  md: "16px"
  lg: "24px"
  xl: "32px"
  xxl: "48px"
---

# DESIGN.md — GabonLLM Portail Institutionnel (Armoiries & Panthère Noire)

## 1. Visual Theme & Atmosphere
L'interface de **GabonLLM** puise directement son identité dans la **symbolique d'État de la République Gabonaise** telle que dépeinte par la Présidence de la République, le Gouvernement et le *Journal Officiel*.
Elle conjugue deux registres complémentaires :
1. **La Majesté de la Panthère Noire (`#101311` Sable Obsidienne)** : Dans l'héraldique officielle conçue par Louis Mühlemann (adoptée en 1963), **deux panthères noires** soutiennent l'écu national et incarnent **la vigilance et le courage** protégeant la Nation. L'en-tête souverain noir obsidienne, rehaussé du filet tricolore (`#009e60` Sinople, `#fcd116` Or, `#3a75c4` Azur), des **Armoiries officielles du Gabon** et des devises *« UNITI PROGREDIEMUR »* et *« UNION • TRAVAIL • JUSTICE »*, ancre immédiatement le système dans cette vigilance institutionnelle.
2. **La Clarté du Parchemin Républicain (`#faf8f2`)** : Pour la consultation prolongée des `5 264` articles de lois, des `242` espèces protégées et des `1 352` indicateurs nationaux, l'espace de travail s'ouvre sur un papier ivoire chaud structuré par des filets nets (`1px solid #d6d1c2`), garantissant une lisibilité scientifique irréprochable.

## 2. Color Palette & Roles
- **Sable Panthère (`#101311` / `#1a1f1c`)** : En-tête institutionnel souverain, carte d'emblème « Vigilance de la Panthère Noire » (garde-fou anti-hallucination & refus hors-domaine `100 %`), pied de page officiel et typographie principale (`#131614`).
- **Sinople Équatorial (`#0d5237` & `#009e60`)** : Représente la forêt équatoriale et l'Okoumé (*Aucoumea klaineana*). Utilisé pour les actions principales, l'état actif du RAG Hybride ChromaDB et les statuts de protection intégrale (contraste AAA `> 9.0:1` sur parchemin).
- **Or Héraldique (`#c8961e` / `#fcd116` / `#8a6206`)** : Représente le soleil équatorial et les trois besants d'or (richesse minérale). Souligne le sceau des armoiries, la devise *« UNION • TRAVAIL • JUSTICE »*, les références d'articles du *Journal Officiel* et l'onglet actif sur fond obsidienne.
- **Azur Maritime (`#1f5aa6` & `#3a75c4`)** : Représente l'océan Atlantique et la nef nationale voguant vers l'avenir. Attribué aux liens de sources juridiques, au listel de la devise et aux métriques analytiques.
- **Parchemin & Surfaces (`#faf8f2`, `#f2efe6`, `#e7e3d6`)** : Hiérarchie calme à trois niveaux pour l'espace de dialogue, les fiches espèces et l'inspecteur de preuves RAG.

## 3. Typography Rules
- **Titres Souverains & Intitulés Législatifs (`Source Serif 4`)** : Confère la solennité d'une publication institutionnelle et académique. `text-wrap: balance` sur tous les titres `<h1>`–`<h3>`.
- **Devises Héraldiques (`Plus Jakarta Sans` 700, capitales espacées `0.14em`)** : Réservées aux inscriptions officielles *« RÉPUBLIQUE GABONAISE »*, *« UNITI PROGREDIEMUR »* et *« UNION • TRAVAIL • JUSTICE »*.
- **Corps Multilingue FR / EN / TR (`Plus Jakarta Sans` 400–600)** : Rendu irréprochable des caractères français (`é, è, ê, œ`) et turcs (`ğ, ü, ş, ı, İ, ö, ç`).
- **Codes Juridiques & Scores Scientifiques (`JetBrains Mono`)** : `font-variant-numeric: tabular-nums` obligatoire sur chaque score (ROUGE-L, chrF++, Perplexité, similarité cosinus, articles, années, FCFA).

## 4. Component Stylings
- **Bandeau Souverain & Blason (`masthead`)** : Liseré supérieur tricolore de `4px` (`Sinople / Or / Azur`), fond Noir Panthère (`#101311`), blason vectoriel officiel `armoiries_gabon.svg` avec dimensions explicites (`width` / `height`), écusson « Garde-Fou Panthère Noire » et compteur vectoriel ChromaDB en direct.
- **Boutons** : Hauteur minimale `42px` desktop / `44px` mobile, rayon `10px`, transitions explicites `background-color 160ms ease, border-color 160ms ease, color 160ms ease, transform 120ms ease` (jamais `transition: all`).
- **Cartes de Preuves RAG & Fiches Espèces** : Fond `#f2efe6`, bordure `1px solid #d6d1c2`, filet latéral gauche `3px` aux couleurs héraldiques selon la nature du document (Sinople pour Biodiversité/Forêts, Or pour Droit/Constitution, Azur pour Économie/Histoire).
- **Bouclier Hors-Domaine « Vigilance Panthère Noire » (`bilgi_yetersizligi`)** : Encadré Noir Obsidienne & Or Héraldique signalant clairement qu'une requête étrangère au Gabon a été interceptée avec `0 %` d'hallucination.

## 5. Layout Principles
- **Bords de contenu strictement égaux (*Equal left & right content edges*)** : Conteneur centré `max-width: 1380px` avec gouttières symétriques (`24px` desktop, `16px` mobile).
- **Architecture fonctionnelle en 4 vues synchronisées dans l'URL (`?tab=chat|explorer|ingest|benchmarks`)** :
  1. **Console IA & RAG (`?tab=chat`)** : Dialogue multilingue à gauche (`minmax(0, 1fr)`) + Inspecteur des Sources Officielles & Symbolique Nationale à droite (`390px`).
  2. **Biodiversité & Panthère du Gabon (`?tab=explorer`)** : Mise en valeur de la *Panthera pardus* (symbole national) et exploration filtrable des `242` espèces répertoriées.
  3. **Traduction & Ingestion JSON (`?tab=ingest`)** : Traducteur spécialisé FR/EN/TR et dépôt JSON à chaud vers ChromaDB + BM25.
  4. **Preuves Scientifiques & Thèse (`?tab=benchmarks`)** : Tableau comparatif des 4 modèles, ablation de perplexité CPT (`-24,55 %`) et courbes expérimentales.

## 6. Depth & Elevation
- Contraste franc entre le bandeau Noir Panthère (`#101311`) et le Parchemin Républicain (`#faf8f2`), séparés par un filet Or Héraldique (`1px solid rgba(200, 150, 30, 0.45)`).
- Zéro flou néon, zéro ombre lourde : uniquement des bordures `1px` ciselées et une ombre douce `0 2px 10px rgba(16, 19, 17, 0.06)` sur la zone de saisie.

## 7. Do's and Don'ts
- **DO** : Utiliser exclusivement le blason vectoriel authentique des **Armoiries de la République Gabonaise** (`armoiries_gabon.svg`, domaine public officiel, Louis Mühlemann 1963) — jamais une imitation approximative dessinée à la main.
- **DO** : Expliquer fidèlement la symbolique institutionnelle (les deux Panthères noires = vigilance et courage ; l'Okoumé = patrimoine forestier ; les 3 besants d'or = richesse minérale ; la nef au pavillon tricolore = le Gabon avançant vers un avenir meilleur).
- **DON'T** : **Interdiction absolue de violet, lavande, magenta ou dégradés cyber/AI-slop**.
- **DON'T** : Aucun élément cliquable non sémantique (`<div onclick>` interdit) ni champ de formulaire dépourvu de `<label>`.

## 8. Responsive Behavior
- **`1440x900` (Desktop)** : En-tête institutionnel complet avec blason, devises et navigation sur une ligne équilibrée ; grille 2 colonnes sans aucun débordement.
- **`1024px` / `768px` (Tablette)** : Passage fluide en pile verticale, bords gauche/droit alignés.
- **`390x844` (Mobile)** : Colonne unique, cibles tactiles `>= 44px`, aucune coupure horizontale (`overflow-x: clip`), blason net et lisible.

## 9. Agent Prompt Guide
Variables racines obligatoires : `--panther-obsidian: #101311`, `--primary-sinople: #0d5237`, `--heraldic-gold: #c8961e`, `--heraldic-azur: #1f5aa6`, `--bg-canvas: #faf8f2`, `--bg-surface: #f2efe6`, `--ink: #131614`, `--hairline: #d6d1c2`.
