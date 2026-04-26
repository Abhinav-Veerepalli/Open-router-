from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Protocol

from openai import OpenAI

from .config import get_settings
from context_store import get_latest_context
import requests

class LLMClient(Protocol):
    def generate(self, prompt: str, model_name: str) -> str: ...

@dataclass
class OpenAIChatClient:
    """OpenAI-based LLM client implementation."""

    api_key: str
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for real LLM response generation.")
        self._client = OpenAI(api_key=self.api_key, timeout=self.timeout_seconds)

    def generate(self, prompt: str, model_name: str) -> str:
        completion = self._client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        content = completion.choices[0].message.content
        return content.strip() if content else ""

@dataclass
class OllamaClient:
    """Local Ollama-based LLM client (fallback)."""

    base_url: str = "http://localhost:11434"

    def generate(self, prompt: str, model_name: str, options: dict) -> str:
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                        "model": model_name,
                        "prompt": prompt,
                        "stream": False,
                        "keep_alive": "10m",   # 🔥 VERY IMPORTANT
                        "options": options
                    },
                timeout=30
            )

            if response.status_code == 200:
                return response.json().get("response", "").strip()
            return f"Ollama error: {response.status_code} - {response.text}"

        except Exception as e:
            return "⚠️ Unable to generate response at the moment"


@dataclass(frozen=True)
class ModelProviderRegistry:
    """Maps router model tiers to provider model names."""

    selected_to_provider_model: Dict[str, str]

    def resolve(self, selected_model: str) -> str:
        if selected_model not in self.selected_to_provider_model:
            raise ValueError(f"Unknown selected_model '{selected_model}'")
        return self.selected_to_provider_model[selected_model]


@lru_cache(maxsize=1)
def get_default_provider_registry() -> ModelProviderRegistry:
    settings = get_settings()
    return ModelProviderRegistry(
        selected_to_provider_model={
            "cheap_model": settings.cheap_model_name,
            "mid_model": settings.mid_model_name,
            "expensive_model": settings.expensive_model_name,
        }
    )


@lru_cache(maxsize=1)
def get_default_llm_client() -> OpenAIChatClient:
    settings = get_settings()
    return OpenAIChatClient(
        api_key=settings.openai_api_key,
        timeout_seconds=settings.openai_timeout_seconds,
    )

def generate_response(prompt: str, selected_model: str) -> str:
    """Generate response using OpenAI if available, else fallback to Ollama."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    context = get_latest_context()
    if context:
        prompt = f"""
    Previous Context:
    Prompt: {context['prompt']}
    Response: {context['response']}

    Current Query:
    {prompt}
    """
    registry = get_default_provider_registry()
    provider_model_name = registry.resolve(selected_model)

    settings = get_settings()

    # 🔷 Try OpenAI first
    if settings.openai_api_key:
        try:
            client = get_default_llm_client()
            return client.generate(prompt=prompt, model_name=provider_model_name)
        except Exception as e:
            print(f"OpenAI failed, falling back to Ollama: {e}")

    # 🔷 Fallback to Ollama
    ollama_model_map = {
        "cheap_model": "tinyllama",
        "mid_model": "tinyllama",
        "expensive_model": "tinyllama"
    }

    ollama_model = ollama_model_map.get(selected_model, "tinyllama")

    # Optional prompt tuning
    if selected_model == "cheap_model":
        options = {"num_predict": 60, "num_ctx": 512}
        prompt = "Answer in one short sentence (Give answer for the question don't give extra):\n" + prompt
    elif selected_model == "expensive_model":
        options = {"num_predict": 180, "num_ctx": 512}
        prompt = "Answer in detail with examples:\n" + prompt
    else:
        options = {"num_predict": 120, "num_ctx": 512}
        prompt = "Explain clearly with moderate detail:\n" + prompt

    ollama_client = OllamaClient()
    return ollama_client.generate(prompt=prompt, model_name=ollama_model, options=options)
