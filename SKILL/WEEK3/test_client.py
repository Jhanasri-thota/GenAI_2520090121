import os
import unittest
from unittest.mock import MagicMock, patch

from pymongo.errors import PyMongoError
import requests

from llm_client import GeminiProvider, LLMClient, LLMResult, OllamaProvider
from usage_logger import UsageLogger


class FakeProvider:
    provider_name = "Test"
    model = "fake-model"

    def generate(self, prompt):
        return LLMResult(
            text="AI stands for Artificial Intelligence.",
            input_tokens=5,
            output_tokens=8,
        )


class FakeLogger:
    def __init__(self):
        self.records = []

    def log_call(self, record):
        self.records.append(record)
        return True


class TestLLMClient(unittest.TestCase):
    def test_generate_and_log_usage(self):
        logger = FakeLogger()
        client = LLMClient(FakeProvider(), logger)

        answer = client.generate("Explain AI")

        self.assertEqual(answer, "AI stands for Artificial Intelligence.")
        self.assertEqual(len(logger.records), 1)
        self.assertEqual(logger.records[0]["total_tokens"], 13)
        self.assertEqual(logger.records[0]["status"], "success")
        self.assertEqual(logger.records[0]["attempts"], 1)
        self.assertEqual(logger.records[0]["cost_type"], "local_inference_cost_not_included")

    @patch.dict(
        os.environ,
        {
            "GEMINI_INPUT_PRICE_PER_MILLION": "0.15",
            "GEMINI_OUTPUT_PRICE_PER_MILLION": "0.60",
        },
        clear=False,
    )
    def test_gemini_cost_estimation(self):
        class FakeGemini:
            provider_name = "Gemini"
            model = "gemini-2.5-flash"

            def generate(self, prompt):
                return LLMResult(text="ok", input_tokens=1000, output_tokens=500)

        logger = FakeLogger()
        client = LLMClient(FakeGemini(), logger)

        answer = client.generate("Hi")

        self.assertEqual(answer, "ok")
        record = logger.records[0]
        self.assertEqual(record["cost_type"], "estimated_hosted_api_cost")
        self.assertAlmostEqual(record["estimated_cost_usd"], 0.00045, places=8)

    @patch("llm_client.time.sleep")
    def test_retry_then_success_on_timeout(self, mock_sleep):
        class FlakyProvider:
            provider_name = "Ollama"
            model = "llama3.2"

            def __init__(self):
                self.calls = 0

            def generate(self, prompt):
                self.calls += 1
                if self.calls == 1:
                    raise requests.exceptions.Timeout("Read timed out")
                return LLMResult(text="Recovered", input_tokens=4, output_tokens=6)

        logger = FakeLogger()
        client = LLMClient(FlakyProvider(), logger)

        answer = client.generate("Retry test")

        self.assertEqual(answer, "Recovered")
        mock_sleep.assert_called_once_with(1)
        self.assertEqual(len(logger.records), 1)
        self.assertEqual(logger.records[0]["status"], "success")
        self.assertEqual(logger.records[0]["attempts"], 2)

    @patch("llm_client.time.sleep")
    def test_logs_failure_after_non_retryable_error(self, mock_sleep):
        class FailingProvider:
            provider_name = "Gemini"
            model = "gemini-2.5-flash"

            def generate(self, prompt):
                raise ValueError("Invalid request payload")

        logger = FakeLogger()
        client = LLMClient(FailingProvider(), logger)

        with self.assertRaises(ValueError):
            client.generate("Bad input")

        mock_sleep.assert_not_called()
        self.assertEqual(len(logger.records), 1)
        record = logger.records[0]
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["attempts"], 1)
        self.assertIsNone(record["total_tokens"])
        self.assertIsNone(record["estimated_cost_usd"])
        self.assertIn("Invalid request payload", record["error"])

    @patch("llm_client.genai.Client")
    def test_gemini_provider_extracts_usage_metadata(self, mock_genai_client):
        mock_response = MagicMock()
        mock_response.text = "Hello from Gemini"
        mock_response.usage_metadata.prompt_token_count = 12
        mock_response.usage_metadata.candidates_token_count = 34
        mock_genai_client.return_value.models.generate_content.return_value = mock_response

        provider = GeminiProvider(api_key="fake-key")
        result = provider.generate("Say hi")

        self.assertEqual(result.text, "Hello from Gemini")
        self.assertEqual(result.input_tokens, 12)
        self.assertEqual(result.output_tokens, 34)
        self.assertEqual(provider.model, "gemini-2.5-flash")

    @patch("llm_client.requests.post")
    def test_ollama_provider_extracts_token_counts(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "response": "Hello from Ollama",
            "prompt_eval_count": 10,
            "eval_count": 25,
        }
        mock_post.return_value = mock_resp

        provider = OllamaProvider(model="llama3.2")
        result = provider.generate("Say hi")

        self.assertEqual(result.text, "Hello from Ollama")
        self.assertEqual(result.input_tokens, 10)
        self.assertEqual(result.output_tokens, 25)
        mock_post.assert_called_once_with(
            "http://localhost:11434/api/generate",
            json={"model": "llama3.2", "prompt": "Say hi", "stream": False},
            timeout=(5, 60),
        )


class TestUsageLogger(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_raises_when_mongodb_uri_missing(self):
        with self.assertRaises(ValueError):
            UsageLogger()

    @patch.dict(os.environ, {"MONGODB_URI": "mongodb://localhost:27017"}, clear=False)
    @patch("usage_logger.MongoClient")
    def test_log_call_success(self, mock_mongo_client):
        mock_client_instance = mock_mongo_client.return_value
        mock_collection = mock_client_instance["llm_monitoring"]["api_usage"]

        logger = UsageLogger()
        saved = logger.log_call({"provider": "Ollama", "status": "success"})

        self.assertTrue(saved)
        mock_client_instance.admin.command.assert_called_once_with("ping")
        mock_collection.insert_one.assert_called_once()
        logger.close()
        mock_client_instance.close.assert_called_once()

    @patch.dict(os.environ, {"MONGODB_URI": "mongodb://localhost:27017"}, clear=False)
    @patch("usage_logger.time.sleep")
    @patch("usage_logger.MongoClient")
    def test_log_call_retries_and_returns_false_on_pymongo_error(self, mock_mongo_client, mock_sleep):
        mock_client_instance = mock_mongo_client.return_value
        mock_collection = mock_client_instance["llm_monitoring"]["api_usage"]
        mock_collection.insert_one.side_effect = PyMongoError("Connection lost")

        logger = UsageLogger()
        saved = logger.log_call({"provider": "Gemini", "status": "failed"})

        self.assertFalse(saved)
        self.assertEqual(mock_collection.insert_one.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)


if __name__ == "__main__":
    unittest.main()
