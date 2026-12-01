import os
from dotenv import load_dotenv

from llm_client import (
    GeminiProvider,
    OllamaProvider,
    LLMClient,
)


def main():
    load_dotenv(override=True)

    provider_name = input("Choose provider (gemini/ollama): ").strip().lower()

    if provider_name == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Gemini API key not found in .env")
        model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        provider = GeminiProvider(api_key, model=model)
    elif provider_name == "ollama":
        model = os.getenv("OLLAMA_MODEL", "llama3.2")
        provider = OllamaProvider(model)
    else:
        raise ValueError("Invalid provider selected")

    client = LLMClient(provider)
    prompt = input("Enter your question: ")
    answer = client.generate(prompt)

    print("\nLLM Response:")
    print(answer)


if __name__ == "__main__":
    main()
