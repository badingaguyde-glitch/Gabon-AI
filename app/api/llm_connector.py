#!/usr/bin/env python3
"""
llm_connector.py — Connecteur d'inférence modulaire et résilient pour GabonLLM (Phase 4).

Supporte automatiquement 3 moteurs d'exécution (par ordre de priorité ou choix explicite) :
1. `remote_openai` : Endpoint distant compatible OpenAI / vLLM / Colab ngrok (`GABONLLM_REMOTE_URL`).
2. `ollama`        : Modèle local `GabonLLM-7B-Instruct-v1.2` quantifié GGUF `Q4_K_M` servi par Ollama (`http://localhost:11434`).
3. `local_rag_cpu` : Moteur de synthèse documentaire déterministe sur CPU local (100% fonctionnel hors-ligne sans GPU),
   respectant les refus hors-domaine (`bilgi_yetersizligi`) en FR / EN / TR et le formatage multilingue/bilingue.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request


SYSTEM_PROMPT_GABONLLM = (
    "Tu es GabonLLM, un assistant expert spécialisé exclusivement sur la République Gabonaise "
    "(biodiversité afrotropicale, faune protégée, droit environnemental et national, "
    "histoire, peuples, institutions et indicateurs socio-économiques du Gabon). "
    "Lorsqu'un contexte documentaire vérifié est fourni, lis-le attentivement et synthétise une réponse complète, "
    "claire et directe en exploitant toutes les informations pertinentes (même implicites ou réparties dans plusieurs sources). "
    "Ne te limite jamais à lister tes domaines : réponds directement à la question posée sur le Gabon. "
    "Tu réponds dans la langue demandée (français, anglais ou turc), fournis des traductions fidèles sur demande, "
    "et refuses poliment uniquement si la question porte sur un autre pays ou un sujet totalement étranger au Gabon."
)

LANGUAGE_INSTRUCTIONS = {
    "fr": "Réponds intégralement en français clair, précis et sourcé.",
    "en": "Respond entirely in accurate, formal English while keeping official French law titles and Latin species names in parentheses.",
    "tr": "Yanıtını tamamen akademik ve doğru bir Türkçe ile ver; resmi Fransızca kanun adlarını ve Latince tür isimlerini parantez içinde koru.",
    "fr-tr": "Réponds d'abord en français sous l'en-tête '**En français :**', puis fournis immédiatement la traduction fidèle en turc sous l'en-tête '**Türkçe çeviri :**'.",
    "fr-en": "Réponds d'abord en français sous l'en-tête '**En français :**', puis fournis immédiatement la traduction fidèle en anglais sous l'en-tête '**English translation :**'.",
}

POLITE_REFUSALS = {
    "fr": (
        "Je ne peux pas répondre à cette demande car elle sort de mon périmètre de spécialisation. "
        "Je suis GabonLLM, un modèle consacré exclusivement à la République Gabonaise "
        "(biodiversité afrotropicale, législation environnementale et nationale, histoire et indicateurs socio-économiques)."
    ),
    "en": (
        "I cannot answer this request because it falls outside my domain of expertise. "
        "I am GabonLLM, a domain-specific model strictly dedicated to the Gabonese Republic "
        "(Afrotropical biodiversity, national and environmental legislation, history, and socio-economic indicators)."
    ),
    "tr": (
        "Bu talebe yanıt veremem; konu uzmanlık kapsamımın dışındadır. "
        "Ben yalnızca Gabon Cumhuriyeti'nin biyoçeşitliliği, korunan türleri, çevre ve ulusal mevzuatı, "
        "tarihi ve sosyo-ekonomik göstergeleri üzerine uzmanlaşmış olan GabonLLM dil modeliyim."
    ),
    "fr-tr": (
        "**En français :**\nJe ne peux pas répondre à cette question car elle sort de mon domaine d'expertise, "
        "qui est strictement limité à la République Gabonaise.\n\n"
        "**Türkçe çeviri :**\nBu soruya yanıt veremem; uzmanlık alanım yalnızca Gabon Cumhuriyeti'nin "
        "biyoçeşitliliği, ulusal mevzuatı ve sosyo-ekonomik göstergeleri ile sınırlıdır."
    ),
    "fr-en": (
        "**En français :**\nJe ne peux pas répondre à cette question car elle sort de mon domaine d'expertise, "
        "qui est strictement limité à la République Gabonaise.\n\n"
        "**English translation :**\nI cannot answer this question because my expertise is strictly limited "
        "to the Gabonese Republic's biodiversity, legislation, and national indicators."
    ),
}

# Glossaire terminologique domaine Gabon pour la traduction déterministe CPU (hors-ligne)
DOMAIN_TERM_MAP_FR_TO_TR = [
    ("En danger critique d'extinction (CR)", "Kritik Düzeyde Tehlikede (CR)"),
    ("En danger (EN)", "Tehlikede (EN)"),
    ("Vulnérable (VU)", "Hassas / Duyarlı (VU)"),
    ("Quasi menacée (NT)", "Tehdide Yakın (NT)"),
    ("Préoccupation mineure (LC)", "Asgari Endişe (LC)"),
    ("Données insuffisantes (DD)", "Yetersiz Veri (DD)"),
    ("Intégralement protégée au Gabon", "Gabon ulusal mevzuatı kapsamında tam koruma altındadır (Intégralement protégée au Gabon)"),
    ("Partiellement protégée", "Kısmi koruma altındadır (Partiellement protégée)"),
    ("Annexe I", "CITES Ek I"),
    ("Annexe II", "CITES Ek II"),
    ("Biodiversité, faune et flore", "Biyoçeşitlilik, Fauna ve Flora"),
    ("Droit et justice", "Hukuk ve Mevzuat"),
    ("Économie et finances", "Ekonomi ve Kamu Maliyesi"),
    ("Environnement et climat", "Çevre ve İklim"),
    ("Santé", "Halk Sağlığı"),
    ("Fiche Espèce Officielle", "Resmi Tür Profili"),
    ("Nom scientifique", "Bilimsel adı"),
    ("Noms français", "Fransızca adları"),
    ("Taxonomie", "Taksonomi"),
    ("Statut UICN", "IUCN Koruma Statüsü"),
    ("Statut CITES", "CITES Sözleşmesi Kaydı"),
    ("Protection nationale au Gabon", "Gabon Ulusal Koruma Durumu"),
    ("Menaces et pressions", "Tehditler ve Baskılar"),
    ("Sites et parcs d'observation au Gabon", "Gabon'daki Gözlem Alanları ve Millî Parklar"),
    ("République Gabonaise", "Gabon Cumhuriyeti"),
]

DOMAIN_TERM_MAP_FR_TO_EN = [
    ("En danger critique d'extinction (CR)", "Critically Endangered (CR)"),
    ("En danger (EN)", "Endangered (EN)"),
    ("Vulnérable (VU)", "Vulnerable (VU)"),
    ("Quasi menacée (NT)", "Near Threatened (NT)"),
    ("Préoccupation mineure (LC)", "Least Concern (LC)"),
    ("Données insuffisantes (DD)", "Data Deficient (DD)"),
    ("Intégralement protégée au Gabon", "Fully protected under Gabonese law (Intégralement protégée au Gabon)"),
    ("Partiellement protégée", "Partially protected under Gabonese law"),
    ("Annexe I", "CITES Appendix I"),
    ("Annexe II", "CITES Appendix II"),
    ("Biodiversité, faune et flore", "Biodiversity, Fauna and Flora"),
    ("Droit et justice", "Law and Justice"),
    ("Économie et finances", "Economy and Finance"),
    ("Environnement et climat", "Environment and Climate"),
    ("Fiche Espèce Officielle", "Official Species Profile"),
    ("Nom scientifique", "Scientific name"),
    ("Noms français", "French names"),
    ("Taxonomie", "Taxonomy"),
    ("Statut UICN", "IUCN Red List Status"),
    ("Statut CITES", "CITES Listing"),
    ("Protection nationale au Gabon", "National Protection in Gabon"),
    ("Menaces et pressions", "Identified Threats"),
    ("Sites et parcs d'observation au Gabon", "Observation Sites and National Parks in Gabon"),
    ("République Gabonaise", "Gabonese Republic"),
]


def apply_domain_glossary_translation(text: str, target_lang: str) -> str:
    out = text.strip()
    if target_lang == "tr":
        for fr_term, tr_term in DOMAIN_TERM_MAP_FR_TO_TR:
            out = out.replace(fr_term, tr_term)
        return f"[Gabon Cumhuriyeti Doğrulanmış Kaynak Özeti — Türkçe]\n{out}"
    if target_lang == "en":
        for fr_term, en_term in DOMAIN_TERM_MAP_FR_TO_EN:
            out = out.replace(fr_term, en_term)
        return f"[Gabonese Republic Verified Source Summary — English]\n{out}"
    return out


class GabonLLMConnector:
    """Connecteur unifié vers Ollama (GGUF local), Endpoint GPU distant (Colab/vLLM) ou Synthèse CPU hors-ligne."""

    def __init__(self):
        self.ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model = os.environ.get("OLLAMA_MODEL", "gabonllm")
        self.remote_url = os.environ.get("GABONLLM_REMOTE_URL", "").rstrip("/")
        self.remote_api_key = os.environ.get("GABONLLM_REMOTE_KEY", "EMPTY")

    def detect_status(self, custom_remote_url: str | None = None) -> dict:
        eff_remote = (custom_remote_url or self.remote_url or "").rstrip("/")
        if eff_remote:
            return {"active_backend": "remote_gpu", "endpoint": eff_remote, "gpu_connected": True}

        # Sonde rapide (400 ms) pour vérifier si Ollama tourne localement avec le modèle GabonLLM
        try:
            req = urllib.request.Request(f"{self.ollama_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=0.45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in data.get("models", [])]
                # Uniquement le modèle GabonLLM fine-tuné (jamais un Qwen2.5 générique qui fausserait la démonstration)
                matching = next((m for m in models if "gabonllm" in m.lower()), None)
                if matching:
                    return {"active_backend": "ollama_local", "model": matching, "gpu_connected": True}
        except Exception:
            pass

        return {
            "active_backend": "grounded_rag_cpu",
            "model": "GabonLLM-RAG-Deterministic-CPU (Ollama/Colab prêt à brancher)",
            "gpu_connected": False,
        }

    def build_base_eos_prompt(self, query: str, context: str, response_language: str) -> str:
        # Aligner exactement sur le gabarit SFT v1.2 / évaluation (69,15 % ROUGE-L)
        q_clean = query.strip()
        lang_suffix = ""
        if response_language != "fr":
            lang_note = LANGUAGE_INSTRUCTIONS.get(response_language, "")
            if lang_note:
                lang_suffix = f"\n{lang_note}"

        if context:
            user_payload = (
                f"[Contexte documentaire vérifié — Gabon]\n{context}\n\n"
                f"Question : {q_clean}{lang_suffix}"
            )
        else:
            user_payload = f"{q_clean}{lang_suffix}"

        return (
            f"### Système:\n{SYSTEM_PROMPT_GABONLLM}\n\n"
            f"### Utilisateur:\n{user_payload}\n\n"
            f"### Assistant:\n"
        )

    def _call_ollama(self, prompt: str, model_name: str, max_tokens: int = 360) -> str | None:
        payload = json.dumps({
            "model": model_name,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "options": {
                "temperature": 0.05,
                "repeat_penalty": 1.12,
                "num_predict": max_tokens,
                "stop": ["<|endoftext|>", "### Utilisateur:", "### Système:"],
            },
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            out = json.loads(resp.read().decode("utf-8"))
            return (out.get("response") or "").strip()

    def _call_remote_endpoint(self, endpoint_url: str, query: str, context: str, response_language: str) -> str | None:
        """Compatible avec un endpoint OpenAI `/v1/chat/completions` ou un tunnel Colab `/generate`."""
        prompt = self.build_base_eos_prompt(query, context, response_language)
        if endpoint_url.endswith("/generate"):
            body = json.dumps({"prompt": prompt, "max_new_tokens": 340}).encode("utf-8")
            target = endpoint_url
        else:
            base = endpoint_url if endpoint_url.endswith("/v1") else f"{endpoint_url}/v1"
            target = f"{base}/chat/completions"
            lang_note = LANGUAGE_INSTRUCTIONS.get(response_language, LANGUAGE_INSTRUCTIONS["fr"])
            user_content = (
                f"[Contexte documentaire vérifié — Gabon]\n{context}\n\nQuestion : {query}\n{lang_note}"
                if context else f"{query}\n{lang_note}"
            )
            body = json.dumps({
                "model": "gabonllm",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_GABONLLM},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.05,
                "max_tokens": 360,
            }).encode("utf-8")

        req = urllib.request.Request(
            target,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.remote_api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if "response" in data:
                return str(data["response"]).strip()
            choices = data.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                return str(msg.get("content") or choices[0].get("text") or "").strip()
        return None

    def _synthesize_cpu_fallback(self, query: str, rag_results: list[dict], response_language: str, use_rag: bool) -> str:
        if not use_rag:
            msg_fr = (
                "Mode sans RAG sélectionné (serveur local sur CPU sans Ollama/GPU actif). "
                "Activez le switch « RAG Hybride ChromaDB » pour interroger en temps réel les 8 648 passages officiels, "
                "ou connectez votre modèle GabonLLM-7B (Ollama GGUF / endpoint GPU Colab) pour tester la mémoire paramétrique pure."
            )
            if response_language == "tr":
                return (
                    "RAG kapalı mod seçildi (yerel CPU üzerinde aktif Ollama/GPU bağlantısı bulunmuyor). "
                    "8.648 doğrulanmış Gabon kaynağını sorgulamak için « RAG Hybride ChromaDB » anahtarını açabilir "
                    "veya parametrik modeli test etmek için GabonLLM-7B (Ollama GGUF / Colab GPU) uç noktasını bağlayabilirsiniz."
                )
            if response_language == "en":
                return (
                    "RAG-disabled mode selected on local CPU (no active Ollama/GPU server detected). "
                    "Enable the 'Hybrid RAG ChromaDB' toggle to query the 8,648 verified Gabon passages, "
                    "or connect your GabonLLM-7B (Ollama GGUF / Colab GPU) endpoint for closed-book inference."
                )
            return msg_fr

        if not rag_results:
            return POLITE_REFUSALS.get(response_language, POLITE_REFUSALS["fr"])

        top = rag_results[0]
        meta = top["metadata"]
        clean_passage = re.sub(r"^\[Gabon\s*\|[^\]]+\]\s*", "", top["text"]).strip()
        title = meta.get("title", "Source officielle Gabon")
        ref = meta.get("reference_code", "")
        src_label = meta.get("source_label", "Archives Gabon")
        ref_str = f" ({ref})" if ref else ""

        fr_answer = (
            f"Selon les sources officielles de la République Gabonaise — **{title}**{ref_str} :\n\n"
            f"{clean_passage}\n\n"
            f"*(Source vérifiée : {src_label} | Catégorie : {meta.get('category', 'general')})*"
        )
        if len(rag_results) > 1 and rag_results[1]["dense_similarity"] >= 0.83:
            sec = rag_results[1]["metadata"]
            sec_txt = re.sub(r"^\[Gabon\s*\|[^\]]+\]\s*", "", rag_results[1]["text"]).strip()[:360]
            fr_answer += f"\n\n**Complément ({sec.get('title', 'Source 2')}) :** {sec_txt}"

        if response_language == "fr":
            return fr_answer
        if response_language == "tr":
            tr_body = apply_domain_glossary_translation(clean_passage, "tr")
            return (
                f"Gabon Cumhuriyeti resmi kaynaklarına göre (**{title}**{ref_str}) :\n\n"
                f"{tr_body}\n\n"
                f"*(Doğrulanmış Kaynak: {src_label} | Kategori: `{meta.get('category', 'general')}`)*"
            )
        if response_language == "en":
            en_body = apply_domain_glossary_translation(clean_passage, "en")
            return (
                f"According to verified sources of the Gabonese Republic (**{title}**{ref_str}):\n\n"
                f"{en_body}\n\n"
                f"*(Verified Source: {src_label} | Category: `{meta.get('category', 'general')}`)*"
            )
        if response_language == "fr-tr":
            tr_body = apply_domain_glossary_translation(clean_passage, "tr")
            return f"**En français :**\n{fr_answer}\n\n**Türkçe çeviri :**\n{tr_body}"
        if response_language == "fr-en":
            en_body = apply_domain_glossary_translation(clean_passage, "en")
            return f"**En français :**\n{fr_answer}\n\n**English translation :**\n{en_body}"
        return fr_answer

    def generate_answer(
        self,
        query: str,
        is_ood_blocked: bool,
        rag_results: list[dict],
        formatted_context: str,
        response_language: str = "fr",
        use_rag: bool = True,
        custom_remote_url: str | None = None,
    ) -> tuple[str, str]:
        """Retourne `(answer_text, backend_used)`."""
        if is_ood_blocked:
            return POLITE_REFUSALS.get(response_language, POLITE_REFUSALS["fr"]), "ood_gatekeeper_sft_policy"

        status = self.detect_status(custom_remote_url=custom_remote_url)
        backend = status["active_backend"]
        ctx = formatted_context if use_rag else ""

        if backend == "remote_gpu":
            try:
                ans = self._call_remote_endpoint(status["endpoint"], query, ctx, response_language)
                if ans:
                    return ans, f"remote_gpu ({status['endpoint']})"
            except Exception:
                pass

        if backend == "ollama_local":
            try:
                prompt = self.build_base_eos_prompt(query, ctx, response_language)
                ans = self._call_ollama(prompt, status["model"])
                if ans:
                    return ans, f"ollama ({status['model']})"
            except Exception:
                pass

        return (
            self._synthesize_cpu_fallback(query, rag_results, response_language, use_rag),
            "grounded_rag_cpu",
        )

    def translate_domain_text(
        self,
        text: str,
        target_lang: str,
        custom_remote_url: str | None = None,
    ) -> tuple[str, str]:
        """Traduit un texte juridique ou écologique du Gabon en préservant les taxons latins et références officielles."""
        t_clean = (text or "").strip()
        if not t_clean:
            return "", "empty"

        lang_names = {"fr": "français", "en": "anglais (English)", "tr": "turc académique (Türkçe)"}
        target_label = lang_names.get(target_lang, "turc académique (Türkçe)")
        trans_query = (
            f"Traduis fidèlement en {target_label} le texte officiel gabonais suivant, "
            f"en conservant intacts les noms scientifiques latins, les codes UICN/CITES et les numéros de lois/articles :\n\n"
            f"« {t_clean} »"
        )

        status = self.detect_status(custom_remote_url=custom_remote_url)
        if status["active_backend"] == "remote_gpu":
            try:
                ans = self._call_remote_endpoint(status["endpoint"], trans_query, "", target_lang)
                if ans:
                    return ans, f"remote_gpu ({status['endpoint']})"
            except Exception:
                pass
        if status["active_backend"] == "ollama_local":
            try:
                prompt = self.build_base_eos_prompt(trans_query, "", target_lang)
                ans = self._call_ollama(prompt, status["model"])
                if ans:
                    return ans, f"ollama ({status['model']})"
            except Exception:
                pass

        return apply_domain_glossary_translation(t_clean, target_lang), "domain_glossary_cpu"
