import sys

from transformers import AutoTokenizer


TOKENIZERS = {
    "BPE - GPT-2": "gpt2",
    "WordPiece - Multilingual BERT": "bert-base-multilingual-cased",
    "SentencePiece - XLM-R": "xlm-roberta-base",
}

TEXTS = {
    "English": "Artificial intelligence is changing the world.",
    "Telugu": "కృత్రిమ మేధస్సు ప్రపంచాన్ని మారుస్తోంది.",
    "Hindi": "कृत्रिम बुद्धिमत्ता दुनिया को बदल रही है।",
}


def configure_utf8_output():
    """Ensure stdout/stderr support UTF-8 so Telugu and Hindi scripts render cleanly."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def load_tokenizers():
    """Load the pretrained Hugging Face tokenizers for BPE, WordPiece, and SentencePiece."""
    loaded = {}
    for display_name, model_name in TOKENIZERS.items():
        print(f"Loading {display_name}...")
        loaded[display_name] = AutoTokenizer.from_pretrained(model_name)
    return loaded


def compare_tokenizers(loaded_tokenizers):
    """Tokenize English, Telugu, and Hindi texts and display pieces, IDs, and counts."""
    for language, text in TEXTS.items():
        print("\n" + "=" * 75)
        print(f"LANGUAGE: {language}")
        print(f"INPUT TEXT: {text}")
        print("=" * 75)

        for tokenizer_name, tokenizer in loaded_tokenizers.items():
            encoded = tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
            )
            token_ids = encoded["input_ids"]
            tokens = tokenizer.convert_ids_to_tokens(token_ids)

            print(f"\n{tokenizer_name}")
            print("Tokens   :", tokens)
            print("Token IDs :", token_ids)
            print("Token count:", len(token_ids))


def main():
    configure_utf8_output()
    tokenizers = load_tokenizers()
    compare_tokenizers(tokenizers)


if __name__ == "__main__":
    main()
