import unittest
from unittest.mock import MagicMock, patch

from llm_client import GeminiProvider, LLMClient, OllamaProvider


class FakeProvider:
    """Fake provider for testing LLMClient without real API calls."""

    def generate(self, prompt):
        return "AI stands for Artificial Intelligence."


class TestLLMClient(unittest.TestCase):
    def test_generate(self):
        provider = FakeProvider()
        client = LLMClient(provider)
        result = client.generate("Explain AI")
        self.assertEqual(
            result,
            "AI stands for Artificial Intelligence.",
        )

    @patch("llm_client.genai.Client")
    def test_gemini_provider_uses_configured_model(self, mock_genai_client):
        mock_response = MagicMock()
        mock_response.text = "Gemini response"
        mock_genai_client.return_value.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="test-key")
        client = LLMClient(provider)
        result = client.generate("Hello")

        self.assertEqual(result, "Gemini response")
        mock_genai_client.return_value.models.generate_content.assert_called_once_with(
            model="gemini-3.8-flash",
            contents="Hello",
        )

    @patch("llm_client.requests.post")
    def test_ollama_provider_calls_local_endpoint(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": "Ollama response"}
        mock_post.return_value = mock_resp

        provider = OllamaProvider(model="llama3.2")
        client = LLMClient(provider)
        result = client.generate("Hello")

        self.assertEqual(result, "Ollama response")
        mock_post.assert_called_once_with(
            "http://localhost:11434/api/generate",
            json={"model": "llama3.2", "prompt": "Hello", "stream": False},
            timeout=120,
        )
        mock_resp.raise_for_status.assert_called_once()


if __name__ == "__main__":
    unittest.main()
