from abc import ABC, abstractmethod
import os

from google import genai
import requests


class LLMProvider(ABC):
    """Abstract base interface for LLM providers."""

    @abstractmethod
    def generate(self, prompt):
        """Generate a text response for the given prompt."""
        pass


class GeminiProvider(LLMProvider):
    """Hosted Google Gemini provider."""

    def __init__(self, api_key, model=None):
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        self.client = genai.Client(api_key=api_key)

    def generate(self, prompt):
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        return response.text


class OllamaProvider(LLMProvider):
    """Local Ollama provider."""

    def __init__(self, model=None, url="http://localhost:11434/api/generate", timeout=120):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.url = url
        self.timeout = timeout

    def generate(self, prompt):
        response = requests.post(
            self.url,
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()["response"]


class LLMClient:
    """Provider-agnostic client that delegates generation to an LLMProvider."""

    def __init__(self, provider):
        self.provider = provider

    def generate(self, prompt):
        return self.provider.generate(prompt)
