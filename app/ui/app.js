/* ==========================================================================
   GabonLLM — Logique Client du Portail Institutionnel (app.js)
   Synchronisation URL (?tab=...), Formatage Intl.*, Accessibilité & Appels REST.
   ========================================================================== */

(() => {
  "use strict";

  const VALID_TABS = new Set(["chat", "explorer", "ingest", "benchmarks"]);
  const STORAGE_ENDPOINT_KEY = "gabonllm_remote_endpoint";

  const nfInt = new Intl.NumberFormat("fr-FR");
  const nfPct = new Intl.NumberFormat("fr-FR", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  const nfScore = new Intl.NumberFormat("fr-FR", {
    minimumFractionDigits: 3,
    maximumFractionDigits: 3,
  });

  const state = {
    activeTab: "chat",
    remoteEndpoint: window.localStorage.getItem(STORAGE_ENDPOINT_KEY) || "",
    categoriesLoaded: false,
    speciesLoaded: false,
    benchmarksLoaded: false,
  };

  /* Sélecteurs DOM */
  const tabLinks = Array.from(document.querySelectorAll(".tab-link[data-tab]"));
  const panels = {
    chat: document.getElementById("panel-chat"),
    explorer: document.getElementById("panel-explorer"),
    ingest: document.getElementById("panel-ingest"),
    benchmarks: document.getElementById("panel-benchmarks"),
  };

  const statusVectorsLabel = document.getElementById("status-vectors-label");
  const engineBadge = document.getElementById("engine-badge");

  /* Tiroir Endpoint */
  const openEndpointBtn = document.getElementById("open-endpoint-btn");
  const endpointDrawer = document.getElementById("endpoint-drawer");
  const endpointForm = document.getElementById("endpoint-form");
  const remoteEndpointInput = document.getElementById("remote-endpoint-input");
  const clearEndpointBtn = document.getElementById("clear-endpoint-btn");
  const closeEndpointBtn = document.getElementById("close-endpoint-btn");
  const endpointStatusMsg = document.getElementById("endpoint-status-msg");

  /* Console Chat & RAG */
  const ragToggle = document.getElementById("rag-toggle");
  const langSelect = document.getElementById("lang-select");
  const categorySelect = document.getElementById("category-select");
  const topkSelect = document.getElementById("topk-select");
  const chatLog = document.getElementById("chat-log");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const chatSubmitBtn = document.getElementById("chat-submit-btn");
  const chatErrorInline = document.getElementById("chat-error-inline");
  const resetChatBtn = document.getElementById("reset-chat-btn");
  const sourcesContainer = document.getElementById("sources-container");
  const sourcesCountPill = document.getElementById("sources-count-pill");
  const askPantherSymbolBtn = document.getElementById("ask-panther-symbol-btn");

  /* Explorateur Espèces */
  const speciesFilterForm = document.getElementById("species-filter-form");
  const speciesSearchInput = document.getElementById("species-search-input");
  const speciesIucnSelect = document.getElementById("species-iucn-select");
  const speciesResetBtn = document.getElementById("species-reset-btn");
  const speciesCountLabel = document.getElementById("species-count-label");
  const speciesGrid = document.getElementById("species-grid");

  /* Traduction & Ingestion JSON */
  const translateForm = document.getElementById("translate-form");
  const translateSourceText = document.getElementById("translate-source-text");
  const translateTargetSelect = document.getElementById("translate-target-select");
  const translateSubmitBtn = document.getElementById("translate-submit-btn");
  const translateOutput = document.getElementById("translate-output");
  const fillSampleTranslationBtn = document.getElementById("fill-sample-translation-btn");

  const ingestForm = document.getElementById("ingest-form");
  const ingestCategorySelect = document.getElementById("ingest-category");
  const ingestSubmitBtn = document.getElementById("ingest-submit-btn");
  const syncFolderOnlyBtn = document.getElementById("sync-folder-only-btn");
  const ingestFeedback = document.getElementById("ingest-feedback");

  /* Benchmarks & Modale */
  const benchmarkTbody = document.getElementById("benchmark-tbody");
  const sourceModal = document.getElementById("source-modal");
  const sourceModalTitle = document.getElementById("source-modal-title");
  const sourceModalMeta = document.getElementById("source-modal-meta");
  const sourceModalBody = document.getElementById("source-modal-body");
  const closeModalBtn = document.getElementById("close-modal-btn");

  /* ========================================================================
     Utilitaires de formatage sécurisé
     ======================================================================== */

  function escapeHtml(raw) {
    return String(raw ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderMarkdownLite(text) {
    const safe = escapeHtml(text);
    const formatted = safe
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.+?)\*/g, "<em>$1</em>")
      .replace(/`([^`]+)`/g, "<code translate=\"no\">$1</code>");
    return formatted
      .split(/\n{2,}/)
      .map((para) => `<p>${para.replace(/\n/g, "<br>")}</p>`)
      .join("");
  }

  /* ========================================================================
     Navigation par onglets synchronisée dans l'URL (?tab=...)
     ======================================================================== */

  function activateTab(tabName, pushHistory = true) {
    const target = VALID_TABS.has(tabName) ? tabName : "chat";
    state.activeTab = target;

    for (const link of tabLinks) {
      const isMatch = link.dataset.tab === target;
      link.classList.toggle("is-active", isMatch);
      if (isMatch) {
        link.setAttribute("aria-current", "page");
      } else {
        link.removeAttribute("aria-current");
      }
    }

    for (const [key, panel] of Object.entries(panels)) {
      if (!panel) continue;
      if (key === target) {
        panel.hidden = false;
        panel.classList.add("is-active");
      } else {
        panel.hidden = true;
        panel.classList.remove("is-active");
      }
    }

    if (pushHistory) {
      const url = new URL(window.location.href);
      url.searchParams.set("tab", target);
      window.history.pushState({ tab: target }, "", url.toString());
    }

    if (target === "explorer" && !state.speciesLoaded) {
      loadSpeciesCatalog();
    } else if (target === "benchmarks" && !state.benchmarksLoaded) {
      loadBenchmarks();
    }
  }

  for (const link of tabLinks) {
    link.addEventListener("click", (ev) => {
      if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey || ev.button !== 0) {
        return;
      }
      ev.preventDefault();
      activateTab(link.dataset.tab, true);
    });
  }

  window.addEventListener("popstate", () => {
    const params = new URLSearchParams(window.location.search);
    activateTab(params.get("tab") || "chat", false);
  });

  /* ========================================================================
     État de santé du système & Catégories officielles
     ======================================================================== */

  async function refreshSystemHealth() {
    try {
      const qs = state.remoteEndpoint
        ? `?remote_endpoint=${encodeURIComponent(state.remoteEndpoint)}`
        : "";
      const resp = await fetch(`/health${qs}`);
      if (!resp.ok) return;
      const data = await resp.json();
      const vecCount = nfInt.format(data.vectordb?.indexed_vectors || 8648);
      statusVectorsLabel.innerHTML = `<span translate="no">ChromaDB</span>&nbsp;: ${vecCount} passages &bull; Garde-fou 100&nbsp;%`;

      const backend = data.llm_inference?.active_backend || "grounded_rag_cpu";
      if (backend === "remote_gpu") {
        engineBadge.textContent = "GPU Distant Connecté (GabonLLM-7B)";
      } else if (backend === "ollama_local") {
        engineBadge.textContent = `Ollama Local (${data.llm_inference.model})`;
      } else {
        engineBadge.textContent = "RAG Hybride RRF (e5-small + BM25)";
      }
    } catch (_err) {
      statusVectorsLabel.textContent = "Serveur API hors-ligne — vérifiez uvicorn.";
    }
  }

  async function loadCategories() {
    try {
      const resp = await fetch("/v1/categories");
      if (!resp.ok) return;
      const data = await resp.json();
      const totalStr = nfInt.format(data.total_passages || 8648);

      categorySelect.innerHTML = `<option value="">Toutes les catégories (${totalStr})</option>`;
      ingestCategorySelect.innerHTML = "";

      for (const cat of data.categories || []) {
        const optFilter = document.createElement("option");
        optFilter.value = cat.id;
        optFilter.textContent = `${cat.label_fr} (${nfInt.format(cat.count)})`;
        categorySelect.appendChild(optFilter);

        const optIngest = document.createElement("option");
        optIngest.value = cat.id;
        optIngest.textContent = `${cat.label_fr} [${cat.id}]`;
        if (cat.id === "biodiversite_faune_flore") {
          optIngest.selected = true;
        }
        ingestCategorySelect.appendChild(optIngest);
      }
      state.categoriesLoaded = true;
    } catch (_err) {
      /* Conservé avec option par défaut */
    }
  }

  /* ========================================================================
     Tiroir Endpoint GPU Distant
     ======================================================================== */

  remoteEndpointInput.value = state.remoteEndpoint;

  function toggleEndpointDrawer(forceOpen) {
    const willOpen = typeof forceOpen === "boolean" ? forceOpen : endpointDrawer.hidden;
    endpointDrawer.hidden = !willOpen;
    openEndpointBtn.setAttribute("aria-expanded", String(willOpen));
    if (willOpen) {
      remoteEndpointInput.focus();
    }
  }

  openEndpointBtn.addEventListener("click", () => toggleEndpointDrawer());
  closeEndpointBtn.addEventListener("click", () => toggleEndpointDrawer(false));

  endpointForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    state.remoteEndpoint = remoteEndpointInput.value.trim();
    if (state.remoteEndpoint) {
      window.localStorage.setItem(STORAGE_ENDPOINT_KEY, state.remoteEndpoint);
      endpointStatusMsg.textContent = `Endpoint GPU enregistré : ${state.remoteEndpoint}.`;
    } else {
      window.localStorage.removeItem(STORAGE_ENDPOINT_KEY);
      endpointStatusMsg.textContent = "Mode local activé (détection Ollama ou synthèse RAG CPU).";
    }
    refreshSystemHealth();
  });

  clearEndpointBtn.addEventListener("click", () => {
    remoteEndpointInput.value = "";
    state.remoteEndpoint = "";
    window.localStorage.removeItem(STORAGE_ENDPOINT_KEY);
    endpointStatusMsg.textContent = "Endpoint distant effacé. Retour au mode local CPU / Ollama.";
    refreshSystemHealth();
  });

  /* ========================================================================
     Console IA & RAG Hybride (POST /v1/chat)
     ======================================================================== */

  function appendChatMessage({ role, htmlContent, badgeText, isOodGuard = false }) {
    const article = document.createElement("article");
    article.className = `msg-card ${role === "user" ? "msg-user" : "msg-assistant"}${
      isOodGuard ? " is-ood-guard" : ""
    }`;

    const authorHtml =
      role === "user"
        ? "<strong>Utilisateur</strong>"
        : `<img src="/static/assets/armoiries_gabon.svg" alt="" aria-hidden="true" width="20" height="19"><strong translate="no">GabonLLM</strong>${
            isOodGuard ? " &bull; Garde-Fou Panthère Noire" : ""
          }`;

    article.innerHTML = `
      <div class="msg-meta">
        <span class="msg-author">${authorHtml}</span>
        <span class="msg-badge">${escapeHtml(badgeText)}</span>
      </div>
      <div class="msg-body">${htmlContent}</div>
    `;
    chatLog.appendChild(article);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function renderCitedSources(sources, isOodRefusal, useRag) {
    sourcesContainer.innerHTML = "";

    if (isOodRefusal) {
      sourcesCountPill.textContent = "Refus OOD (100 %)";
      const shield = document.createElement("div");
      shield.className = "ood-shield-card";
      shield.innerHTML = `
        <div class="ood-shield-head">
          <img src="/static/assets/panthere_noire_gabon.svg" alt="" aria-hidden="true" width="24" height="42">
          <div>
            <strong>Bouclier Panthère Noire Activé</strong>
            <div style="font-size:11.5px;opacity:0.85;" translate="no">Politique SFT v1.2 : bilgi_yetersizligi</div>
          </div>
        </div>
        <p>
          Cette requête porte sur un sujet extérieur à la République Gabonaise. Aucun passage n’a été injecté afin d’empêcher toute hallucination hors-périmètre.
        </p>
      `;
      sourcesContainer.appendChild(shield);
      return;
    }

    if (!useRag) {
      sourcesCountPill.textContent = "RAG Désactivé";
      sourcesContainer.innerHTML = `
        <p class="empty-sources-note">
          Le switch <strong>RAG Hybride</strong> est désactivé&nbsp;: aucune source externe n’a été transmise au modèle pour ce tour.
        </p>
      `;
      return;
    }

    if (!sources || sources.length === 0) {
      sourcesCountPill.textContent = "0 source";
      sourcesContainer.innerHTML = `<p class="empty-sources-note">Aucun passage correspondant dans la catégorie sélectionnée.</p>`;
      return;
    }

    sourcesCountPill.textContent = `${sources.length} source${sources.length > 1 ? "s" : ""}`;

    for (const src of sources) {
      const meta = src.metadata || {};
      const cat = meta.category || "general";
      const catClass =
        cat.includes("biodiversite") || cat.includes("environnement") || cat.includes("agriculture")
          ? "cat-bio"
          : cat.includes("economie") || cat.includes("histoire") || cat.includes("sante")
          ? "cat-eco"
          : "";

      const refStr = meta.reference_code ? ` • ${meta.reference_code}` : "";
      const cleanExcerpt = String(src.text || "").replace(/^\[Gabon\s*\|[^\]]+\]\s*/, "");

      const card = document.createElement("div");
      card.className = `source-item ${catClass}`;
      card.innerHTML = `
        <div class="source-top">
          <span class="source-rank">[Source ${src.rank}]${escapeHtml(refStr)}</span>
          <span class="score-chip" translate="no">Cos ${nfScore.format(src.dense_similarity || 0)} &bull; BM25 ${nfScore.format(src.bm25_score || 0)}</span>
        </div>
        <div class="source-title">${escapeHtml(meta.title || "Document officiel Gabon")}</div>
        <div class="source-excerpt">${escapeHtml(cleanExcerpt)}</div>
        <div class="source-footer">
          <span class="source-cat-tag" translate="no">${escapeHtml(cat)}</span>
          <button type="button" class="btn-link-source" data-chunk-id="${escapeHtml(src.chunk_id)}">
            Lire l’extrait complet
          </button>
        </div>
      `;
      sourcesContainer.appendChild(card);
    }
  }

  async function submitChatQuery(queryText) {
    const trimmed = queryText.trim();
    if (trimmed.length < 2) {
      chatErrorInline.textContent = "Veuillez saisir une question d’au moins 2 caractères.";
      chatInput.focus();
      return;
    }

    const useRag = ragToggle.checked;
    const lang = langSelect.value;
    const category = categorySelect.value || null;
    const topK = Number.parseInt(topkSelect.value, 10) || 4;

    appendChatMessage({
      role: "user",
      htmlContent: `<p>${escapeHtml(trimmed)}</p>`,
      badgeText: `${lang.toUpperCase()} • ${useRag ? "Avec RAG" : "Sans RAG"}`,
    });

    chatSubmitBtn.disabled = true;
    chatSubmitBtn.textContent = "Recherche hybride en cours…";
    chatErrorInline.textContent = "Interrogation de ChromaDB (e5-small) et de l’index Okapi BM25…";

    try {
      const resp = await fetch("/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: trimmed,
          use_rag: useRag,
          response_language: lang,
          category,
          top_k: topK,
          remote_endpoint: state.remoteEndpoint || null,
        }),
      });

      if (!resp.ok) {
        throw new Error(`Erreur HTTP ${resp.status}`);
      }

      const data = await resp.json();
      const latencyStr = `${nfInt.format(Math.round(data.latency_ms || 0))} ms`;
      const badge = data.is_ood_refusal
        ? `Refus Hors-Domaine • ${latencyStr}`
        : `${data.backend_used} • ${latencyStr}`;

      appendChatMessage({
        role: "assistant",
        htmlContent: renderMarkdownLite(data.answer),
        badgeText: badge,
        isOodGuard: Boolean(data.is_ood_refusal),
      });

      renderCitedSources(data.sources, Boolean(data.is_ood_refusal), Boolean(data.use_rag));
      chatErrorInline.textContent = `Réponse générée en ${latencyStr}. Cliquez sur une source à droite pour consulter le texte intégral.`;
    } catch (err) {
      chatErrorInline.textContent = `Échec de la requête (${err.message}). Vérifiez que le serveur FastAPI est actif.`;
    } finally {
      chatSubmitBtn.disabled = false;
      chatSubmitBtn.textContent = "Interroger GabonLLM";
    }
  }

  chatForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const q = chatInput.value;
    chatInput.value = "";
    submitChatQuery(q);
  });

  chatInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      chatForm.requestSubmit();
    }
  });

  for (const chip of document.querySelectorAll(".prompt-chip")) {
    chip.addEventListener("click", () => {
      const q = chip.dataset.query || "";
      const targetLang = chip.dataset.lang || "fr";
      langSelect.value = targetLang;
      categorySelect.value = "";
      submitChatQuery(q);
    });
  }

  askPantherSymbolBtn.addEventListener("click", () => {
    activateTab("chat", true);
    langSelect.value = "fr";
    categorySelect.value = "";
    ragToggle.checked = true;
    submitChatQuery(
      "Quel est le statut de conservation UICN, CITES et de protection nationale de Panthera pardus (Panthère / Léopard) au Gabon ?"
    );
  });

  resetChatBtn.addEventListener("click", () => {
    chatLog.innerHTML = `
      <article class="msg-card msg-assistant">
        <div class="msg-meta">
          <span class="msg-author">
            <img src="/static/assets/armoiries_gabon.svg" alt="" aria-hidden="true" width="20" height="19">
            <strong translate="no">GabonLLM</strong> &bull; Conversation réinitialisée
          </span>
          <span class="msg-badge">Prêt</span>
        </div>
        <div class="msg-body">
          <p>L’historique a été effacé. Sélectionnez une question de démonstration ou saisissez votre requête ci-dessous.</p>
        </div>
      </article>
    `;
    sourcesCountPill.textContent = "En attente";
    sourcesContainer.innerHTML = `<p class="empty-sources-note">Les sources citées s’afficheront ici dès votre prochaine question.</p>`;
  });

  /* Modale de lecture intégrale d'une source */
  sourcesContainer.addEventListener("click", async (ev) => {
    const btn = ev.target.closest(".btn-link-source");
    if (!btn) return;
    const chunkId = btn.dataset.chunkId;
    if (!chunkId) return;

    try {
      const resp = await fetch(`/v1/sources/${encodeURIComponent(chunkId)}`);
      if (!resp.ok) return;
      const chunk = await resp.json();
      sourceModalTitle.textContent = chunk.title || "Passage Officiel GabonLLM";
      sourceModalMeta.textContent = `ID : ${chunk.chunk_id} • Catégorie : ${chunk.category} • Source : ${
        chunk.source_label || "Archives Gabon"
      }`;
      sourceModalBody.textContent = chunk.text || "";
      if (typeof sourceModal.showModal === "function") {
        sourceModal.showModal();
      }
    } catch (_err) {
      /* Ignorer si hors-ligne */
    }
  });

  closeModalBtn.addEventListener("click", () => {
    if (sourceModal.open) sourceModal.close();
  });

  sourceModal.addEventListener("click", (ev) => {
    if (ev.target === sourceModal) sourceModal.close();
  });

  /* ========================================================================
     VUE 2 : Explorateur Biodiversité (GET /v1/species)
     ======================================================================== */

  async function loadSpeciesCatalog() {
    speciesCountLabel.textContent = "Chargement de l’inventaire national…";
    try {
      const q = speciesSearchInput.value.trim();
      const iucn = speciesIucnSelect.value;
      const params = new URLSearchParams({ limit: "36" });
      if (q) params.set("q", q);
      if (iucn) params.set("iucn", iucn);

      const resp = await fetch(`/v1/species?${params.toString()}`);
      if (!resp.ok) throw new Error("Erreur API espèces");
      const data = await resp.json();
      state.speciesLoaded = true;

      const total = data.total_matching || 0;
      const list = data.species || [];
      speciesCountLabel.textContent = `${nfInt.format(total)} espèce${
        total > 1 ? "s" : ""
      } répertoriée${total > 1 ? "s" : ""} correspondant aux critères (affichage des ${list.length} premières par priorité UICN).`;

      speciesGrid.innerHTML = "";
      if (list.length === 0) {
        speciesGrid.innerHTML = `<p class="empty-sources-note">Aucune espèce ne correspond à ce filtre. Essayez « Panthera », « Gorilla » ou réinitialisez la recherche.</p>`;
        return;
      }

      for (const sp of list) {
        const iucnCode = (sp.iucn_status || "NE").toUpperCase();
        const iucnClass = `iucn-${iucnCode.toLowerCase()}`;
        const frName = (sp.common_names_fr || []).join(", ") || "Nom vernaculaire non renseigné";
        const enName = (sp.common_names_en || []).slice(0, 2).join(", ");
        const tax = sp.taxonomy || {};
        const taxLine = [tax.class, tax.order, tax.family].filter(Boolean).join(" • ") || sp.category;

        const protectionFact = (sp.facts || []).find((f) => f.predicate === "national_protection");
        const citesFact = (sp.facts || []).find((f) => f.predicate === "cites_appendix");

        const card = document.createElement("article");
        card.className = "species-card";
        card.innerHTML = `
          <div>
            <div class="species-card-top">
              <h3 translate="no">${escapeHtml(sp.scientific_name)}</h3>
              <span class="badge-iucn ${escapeHtml(iucnClass)}" translate="no">UICN&nbsp;: ${escapeHtml(iucnCode)}</span>
            </div>
            <div class="species-common">${escapeHtml(frName)}</div>
            <div class="species-meta-list" style="margin-top:8px;">
              <span><strong>Taxonomie&nbsp;:</strong> <span translate="no">${escapeHtml(taxLine)}</span></span>
              ${enName ? `<span><strong>Anglais&nbsp;:</strong> ${escapeHtml(enName)}</span>` : ""}
              ${
                protectionFact
                  ? `<span><strong>Droit gabonais&nbsp;:</strong> ${escapeHtml(String(protectionFact.value))}</span>`
                  : ""
              }
              ${
                citesFact
                  ? `<span><strong>CITES&nbsp;:</strong> ${escapeHtml(String(citesFact.value))}</span>`
                  : ""
              }
            </div>
          </div>
          <button
            type="button"
            class="btn-secondary"
            data-ask-species="${escapeHtml(sp.scientific_name)}"
          >
            Interroger GabonLLM sur cette espèce
          </button>
        `;
        speciesGrid.appendChild(card);
      }
    } catch (_err) {
      speciesCountLabel.textContent = "Impossible de charger le catalogue des espèces.";
    }
  }

  speciesFilterForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    loadSpeciesCatalog();
  });

  speciesResetBtn.addEventListener("click", () => {
    speciesSearchInput.value = "";
    speciesIucnSelect.value = "";
    loadSpeciesCatalog();
  });

  document.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-ask-species]");
    if (!btn) return;
    const sciName = btn.dataset.askSpecies;
    if (!sciName) return;
    activateTab("chat", true);
    ragToggle.checked = true;
    categorySelect.value = "biodiversite_faune_flore";
    submitChatQuery(
      `Quel est le statut de conservation UICN, CITES et de protection nationale de ${sciName} au Gabon ?`
    );
  });

  /* ========================================================================
     VUE 3 : Traduction Spécialisée & Ingestion JSON
     ======================================================================== */

  fillSampleTranslationBtn.addEventListener("click", () => {
    translateSourceText.value =
      "Fiche Espèce Officielle — République Gabonaise. Nom scientifique : Panthera pardus. Noms français : Panthère, Léopard. Statut UICN : Vulnérable (VU). Statut CITES : Annexe I. Protection nationale au Gabon : Intégralement protégée au Gabon.";
    translateTargetSelect.value = "tr";
    translateSourceText.focus();
  });

  translateForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const srcText = translateSourceText.value.trim();
    if (!srcText) return;

    translateSubmitBtn.disabled = true;
    translateSubmitBtn.textContent = "Traduction en cours…";
    translateOutput.textContent = "Application de la terminologie officielle gabonaise en cours…";

    try {
      const resp = await fetch("/v1/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: srcText,
          target_lang: translateTargetSelect.value,
          remote_endpoint: state.remoteEndpoint || null,
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      translateOutput.textContent = `${data.translated_text}\n\n— Moteur : ${data.backend_used} (${nfInt.format(
        Math.round(data.latency_ms || 0)
      )} ms)`;
    } catch (err) {
      translateOutput.textContent = `Erreur lors de la traduction (${err.message}).`;
    } finally {
      translateSubmitBtn.disabled = false;
      translateSubmitBtn.textContent = "Traduire le Texte";
    }
  });

  async function runRagIngestion(payloadOrNull) {
    ingestSubmitBtn.disabled = true;
    syncFolderOnlyBtn.disabled = true;
    ingestFeedback.textContent = "Synchronisation et vectorisation ChromaDB + BM25 en cours…";

    try {
      const resp = await fetch("/v1/rag/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payloadOrNull ? JSON.stringify(payloadOrNull) : "null",
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      const st = data.ingestion_stats || {};
      ingestFeedback.textContent =
        `Synchronisation réussie !\n` +
        (data.saved_json_file ? `• Fichier enregistré : ${data.saved_json_file}\n` : "") +
        `• Nouveaux passages ajoutés : ${nfInt.format(st.added_chunks || 0)}\n` +
        `• Total ChromaDB actif : ${nfInt.format(st.total_chroma_vectors || 8648)} vecteurs.`;

      await Promise.all([refreshSystemHealth(), loadCategories()]);
    } catch (err) {
      ingestFeedback.textContent = `Échec de la synchronisation RAG (${err.message}). Vérifiez que chaque texte compte au moins 15 caractères.`;
    } finally {
      ingestSubmitBtn.disabled = false;
      syncFolderOnlyBtn.disabled = false;
    }
  }

  ingestForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const payload = {
      title: document.getElementById("ingest-title").value.trim(),
      category: ingestCategorySelect.value || "general",
      reference: document.getElementById("ingest-reference").value.trim(),
      source: document.getElementById("ingest-source").value.trim(),
      year: Number.parseInt(document.getElementById("ingest-year").value, 10) || 2026,
      text: document.getElementById("ingest-text").value.trim(),
    };
    runRagIngestion(payload).then(() => {
      document.getElementById("ingest-title").value = "";
      document.getElementById("ingest-reference").value = "";
      document.getElementById("ingest-text").value = "";
    });
  });

  syncFolderOnlyBtn.addEventListener("click", () => {
    runRagIngestion(null);
  });

  /* ========================================================================
     VUE 4 : Benchmarks Scientifiques (GET /v1/benchmarks)
     ======================================================================== */

  async function loadBenchmarks() {
    try {
      const resp = await fetch("/v1/benchmarks");
      if (!resp.ok) throw new Error("Erreur benchmarks");
      const data = await resp.json();
      state.benchmarksLoaded = true;

      const models = data.models || {};
      const entries = Object.entries(models);
      if (entries.length === 0) return;

      benchmarkTbody.innerHTML = "";
      for (const [key, entry] of entries) {
        const displayName = entry.display_name || key;
        const ov = entry.results?.overall_metrics || {};
        const sf = entry.results?.safety_and_ood_boundary || {};
        const isBest = key.includes("rag") || displayName.includes("RAG");

        const tr = document.createElement("tr");
        if (isBest) tr.className = "is-best-row";
        tr.innerHTML = `
          <td>${escapeHtml(displayName)}</td>
          <td class="num-col">${nfPct.format(ov.rougeL_pct ?? 0)}&nbsp;%</td>
          <td class="num-col">${nfPct.format(ov.rouge1_pct ?? 0)}&nbsp;%</td>
          <td class="num-col">${nfPct.format(ov.chrf_pp_pct ?? 0)}&nbsp;%</td>
          <td class="num-col">${nfPct.format(ov.factual_entity_recall_pct ?? 0)}&nbsp;%</td>
          <td class="num-col">${nfPct.format(sf.ood_true_refusal_rate_pct ?? 0)}&nbsp;% (${escapeHtml(sf.ood_refused_count || "0/12")})</td>
          <td class="num-col">${nfPct.format(sf.indomain_false_refusal_rate_pct ?? 0)}&nbsp;%</td>
          <td class="num-col">${nfPct.format(ov.clean_generation_rate_pct ?? 0)}&nbsp;%</td>
        `;
        benchmarkTbody.appendChild(tr);
      }
    } catch (_err) {
      benchmarkTbody.innerHTML = `<tr><td colspan="8">Impossible de charger evaluation/benchmark_summary.json.</td></tr>`;
    }
  }

  /* ========================================================================
     Initialisation au chargement
     ======================================================================== */

  /* Garde de navigation en cas de brouillon JSON non enregistré */
  window.addEventListener("beforeunload", (ev) => {
    const draftTitle = document.getElementById("ingest-title")?.value.trim() || "";
    const draftText = document.getElementById("ingest-text")?.value.trim() || "";
    if (draftTitle.length > 0 || draftText.length > 20) {
      ev.preventDefault();
      ev.returnValue = "";
    }
  });

  const initParams = new URLSearchParams(window.location.search);
  const initialTab = initParams.get("tab") || "chat";
  activateTab(initialTab, false);
  refreshSystemHealth();
  loadCategories();
})();
