#!/usr/bin/env python3
"""inference.py — connecteur d'inférence unique pour tous les scripts d'évaluation.

Les quatre scripts d'évaluation doivent interroger trois modèles différents
(`Base`, `CPT`, `CPT+SFT`) servis de manières très différentes : le modèle de
référence depuis Hugging Face, les modèles entraînés depuis Google Drive, un
GGUF depuis Ollama, ou encore un point de terminaison vLLM exposé depuis Colab.
Centraliser cette logique ici évite de la dupliquer quatre fois et garantit que
les trois modèles sont interrogés avec exactement les mêmes paramètres de
génération — condition nécessaire pour que la comparaison soit honnête.

Backends pris en charge
    hf      : transformers en local (GPU requis dès quelques milliards de paramètres)
    ollama  : serveur Ollama local, format GGUF (http://localhost:11434)
    openai  : toute API compatible OpenAI (vLLM, endpoint Colab via ngrok)
    echo    : backend de test, renvoie une réponse fixe (sert aux tests unitaires
              des métriques, sans GPU)

Usage programmatique :
    from inference import ModelClient
    client = ModelClient.from_spec("ollama:gabonllm")
    print(client.chat("Quel est le statut UICN du mandrill ?"))
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import sys
import time
import urllib.error
import urllib.request

DEFAULT_SYSTEM_PROMPT = (
    "Tu es GabonLLM, un assistant spécialisé sur la République Gabonaise : "
    "biodiversité afrotropicale, droit de l'environnement, indicateurs "
    "socio-économiques et histoire nationale. Tu réponds dans la langue "
    "demandée par l'utilisateur (français, anglais ou turc) et tu cites tes "
    "sources. Si une information ne figure pas dans ton domaine, tu le dis "
    "clairement au lieu d'inventer."
)

#: Paramètres de génération partagés. Température basse : on évalue la
#: justesse factuelle, pas la créativité, et une température élevée rendrait les
#: scores non reproductibles d'une exécution à l'autre.
GEN_DEFAULTS = {
    "temperature": 0.0,
    "top_p": 1.0,
    "max_new_tokens": 512,
    "seed": 42,
}


@dataclass
class ModelClient:
    """Client d'inférence uniforme."""

    backend: str
    model: str
    base_url: str | None = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    gen: dict = field(default_factory=lambda: dict(GEN_DEFAULTS))
    _hf = None  # (model, tokenizer) chargés paresseusement

    # -- construction -------------------------------------------------------

    @classmethod
    def from_spec(cls, spec: str, **kwargs) -> "ModelClient":
        """Construit un client depuis une spécification ``backend:identifiant``.

        Exemples :
            ``hf:Qwen/Qwen2.5-3B-Instruct``
            ``hf:/content/drive/MyDrive/GabonLLM/models/GabonLLM-3B-CPT/merged_16bit``
            ``ollama:gabonllm``
            ``openai:gabonllm@http://localhost:8000/v1``
            ``echo:test``
        """
        if ":" not in spec:
            raise ValueError(
                f"Spécification invalide : {spec!r}. Format attendu : backend:modele "
                "(hf, ollama, openai, echo)."
            )
        backend, rest = spec.split(":", 1)
        base_url = None
        if "@" in rest:
            rest, base_url = rest.rsplit("@", 1)
        if backend == "ollama" and not base_url:
            base_url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
        if backend == "openai" and not base_url:
            base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")
        return cls(backend=backend, model=rest, base_url=base_url, **kwargs)

    # -- interface publique -------------------------------------------------

    def chat(self, user_message: str, system_prompt: str | None = None) -> str:
        """Une question, une réponse. Lève une exception en cas d'échec réseau."""
        system = system_prompt if system_prompt is not None else self.system_prompt
        if self.backend == "echo":
            return f"[echo] {user_message}"
        if self.backend == "ollama":
            return self._chat_ollama(system, user_message)
        if self.backend == "openai":
            return self._chat_openai(system, user_message)
        if self.backend == "hf":
            return self._chat_hf(system, user_message)
        raise ValueError(f"Backend inconnu : {self.backend}")

    def logprobs_available(self) -> bool:
        """La perplexité exige l'accès aux logits : seul le backend ``hf`` les expose."""
        return self.backend == "hf"

    # -- implémentations ----------------------------------------------------

    def _post_json(self, url: str, payload: dict, timeout: int = 300) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        token = os.environ.get("OPENAI_API_KEY")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        last_error = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Échec de la requête vers {url} après 3 tentatives : {last_error}")

    def _chat_ollama(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": self.gen["temperature"],
                "top_p": self.gen["top_p"],
                "num_predict": self.gen["max_new_tokens"],
                "seed": self.gen["seed"],
            },
        }
        out = self._post_json(f"{self.base_url}/api/chat", payload)
        return (out.get("message") or {}).get("content", "").strip()

    def _chat_openai(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.gen["temperature"],
            "top_p": self.gen["top_p"],
            "max_tokens": self.gen["max_new_tokens"],
            "seed": self.gen["seed"],
        }
        out = self._post_json(f"{self.base_url}/chat/completions", payload)
        return out["choices"][0]["message"]["content"].strip()

    def _load_hf(self):
        if self._hf is not None:
            return self._hf
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Le backend 'hf' requiert transformers et torch : "
                "pip install -r evaluation/requirements-eval.txt"
            ) from exc

        tokenizer = AutoTokenizer.from_pretrained(self.model)
        model = AutoModelForCausalLM.from_pretrained(
            self.model,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            load_in_4bit=bool(int(os.environ.get("EVAL_LOAD_4BIT", "0"))),
        )
        model.eval()
        object.__setattr__(self, "_hf", (model, tokenizer))
        return self._hf

    def _chat_hf(self, system: str, user: str) -> str:
        import torch

        model, tokenizer = self._load_hf()
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            # Modèle Base sans gabarit de conversation (cas du modèle CPT seul).
            prompt = f"{system}\n\nQuestion : {user}\nRéponse :"

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=self.gen["max_new_tokens"],
                do_sample=self.gen["temperature"] > 0,
                temperature=max(self.gen["temperature"], 1e-6),
                top_p=self.gen["top_p"],
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True).strip()

    def hf_model_and_tokenizer(self):
        """Accès direct au couple (modèle, tokenizer) pour le calcul de perplexité."""
        if self.backend != "hf":
            raise RuntimeError(
                f"La perplexité exige le backend 'hf' ; reçu '{self.backend}'. "
                "Un serveur Ollama ou OpenAI n'expose pas les logits."
            )
        return self._load_hf()


def self_test() -> int:
    """Vérifie le parsing des spécifications sans GPU ni réseau."""
    cases = {
        "hf:Qwen/Qwen2.5-3B-Instruct": ("hf", "Qwen/Qwen2.5-3B-Instruct", None),
        "ollama:gabonllm": ("ollama", "gabonllm", "http://localhost:11434"),
        "openai:m@http://x:8000/v1": ("openai", "m", "http://x:8000/v1"),
        "echo:test": ("echo", "test", None),
    }
    ok = True
    for spec, (backend, model, url) in cases.items():
        c = ModelClient.from_spec(spec)
        good = c.backend == backend and c.model == model and (url is None or c.base_url == url)
        print(f"  {'OK  ' if good else 'ÉCHEC'} {spec:<40} -> {c.backend} / {c.model} / {c.base_url}")
        ok &= good

    client = ModelClient.from_spec("echo:test")
    reply = client.chat("bonjour")
    print(f"  {'OK  ' if reply.startswith('[echo]') else 'ÉCHEC'} backend echo -> {reply!r}")
    ok &= reply.startswith("[echo]")
    return 0 if ok else 1


if __name__ == "__main__":
    print("Auto-test du connecteur d'inférence :")
    sys.exit(self_test())
