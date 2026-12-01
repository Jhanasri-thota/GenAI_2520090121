import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import call, patch

import tokenizer_comparison as tc


class StubTokenizer:
    """Deterministic stub tokenizer mimicking Hugging Face AutoTokenizer API."""

    def __init__(self, prefix):
        self.prefix = prefix
        self.calls = []

    def __call__(self, text, add_special_tokens=True, truncation=False):
        self.calls.append(
            {
                "text": text,
                "add_special_tokens": add_special_tokens,
                "truncation": truncation,
            }
        )
        words = text.split()
        ids = list(range(100, 100 + len(words)))
        return {"input_ids": ids}

    def convert_ids_to_tokens(self, token_ids):
        return [f"{self.prefix}_{idx}" for idx in token_ids]


class TestTokenizerComparison(unittest.TestCase):
    def test_expected_models_configured(self):
        self.assertEqual(
            tc.TOKENIZERS,
            {
                "BPE - GPT-2": "gpt2",
                "WordPiece - Multilingual BERT": "bert-base-multilingual-cased",
                "SentencePiece - XLM-R": "xlm-roberta-base",
            },
        )

    def test_multilingual_texts_preserve_unicode_scripts(self):
        self.assertEqual(set(tc.TEXTS.keys()), {"English", "Telugu", "Hindi"})
        for text in tc.TEXTS.values():
            self.assertTrue(text.strip())
            self.assertNotIn("\ufffd", text)

        self.assertTrue(any("\u0c00" <= ch <= "\u0c7f" for ch in tc.TEXTS["Telugu"]))
        self.assertTrue(any("\u0900" <= ch <= "\u097f" for ch in tc.TEXTS["Hindi"]))

    @patch("tokenizer_comparison.AutoTokenizer.from_pretrained")
    def test_load_tokenizers_loads_all_three_models(self, mock_from_pretrained):
        mock_from_pretrained.side_effect = ["tok_gpt2", "tok_mbert", "tok_xlmr"]

        loaded = tc.load_tokenizers()

        self.assertEqual(
            loaded,
            {
                "BPE - GPT-2": "tok_gpt2",
                "WordPiece - Multilingual BERT": "tok_mbert",
                "SentencePiece - XLM-R": "tok_xlmr",
            },
        )
        mock_from_pretrained.assert_has_calls(
            [
                call("gpt2"),
                call("bert-base-multilingual-cased"),
                call("xlm-roberta-base"),
            ]
        )

    def test_compare_tokenizers_prints_tokens_ids_and_counts(self):
        stubs = {
            "BPE - GPT-2": StubTokenizer("bpe"),
            "WordPiece - Multilingual BERT": StubTokenizer("wp"),
            "SentencePiece - XLM-R": StubTokenizer("sp"),
        }

        buf = io.StringIO()
        with redirect_stdout(buf):
            tc.compare_tokenizers(stubs)
        output = buf.getvalue()

        for language, text in tc.TEXTS.items():
            self.assertIn(f"LANGUAGE: {language}", output)
            self.assertIn(f"INPUT TEXT: {text}", output)

        for name, stub in stubs.items():
            self.assertIn(name, output)
            self.assertEqual(len(stub.calls), 3)
            for c in stub.calls:
                self.assertTrue(c["add_special_tokens"])
                self.assertFalse(c["truncation"])

        self.assertIn("Tokens   :", output)
        self.assertIn("Token IDs :", output)
        self.assertIn("Token count:", output)

    @patch("tokenizer_comparison.compare_tokenizers")
    @patch("tokenizer_comparison.load_tokenizers")
    def test_main_runs_load_and_compare(self, mock_load, mock_compare):
        mock_load.return_value = {"stub": object()}
        tc.main()
        mock_load.assert_called_once_with()
        mock_compare.assert_called_once_with(mock_load.return_value)


if __name__ == "__main__":
    unittest.main()
