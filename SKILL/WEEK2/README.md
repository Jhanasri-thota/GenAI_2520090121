# Week 2 – Provider-Agnostic LLM Client (Gemini & Ollama)

## 1. Objective
Build a provider-agnostic LLM client in Python that exposes a single unified interface (`LLMClient` + `LLMProvider`) over both a hosted cloud API (**Google Gemini**) and a local LLM runtime (**Ollama**).

## 2. Technologies Used
- Python 3.12
- Google GenAI SDK (`google-genai`)
- Ollama (`llama3.2`) via local HTTP API (`http://localhost:11434/api/generate`)
- `requests`
- `python-dotenv`
- `unittest` / `pytest`

## 3. Project Structure
```text
WEEK2/
├── .env.example
├── .gitignore
├── llm_client.py
├── main.py
├── test_client.py
├── requirements.txt
├── README.md
└── outputs/
    └── test_and_run_output.txt
```

## 4. Architecture & Implementation
- `LLMProvider(ABC)` (`llm_client.py`): Abstract base class defining `generate(self, prompt)`.
- `GeminiProvider(LLMProvider)`: Connects to Google Gemini via `genai.Client(api_key=...)` using configurable `GEMINI_MODEL` (defaults to `gemini-3.8-flash`).
- `OllamaProvider(LLMProvider)`: Sends non-streaming requests to local Ollama (`http://localhost:11434/api/generate`) using configurable `OLLAMA_MODEL` (defaults to `llama3.2`).
- `LLMClient`: Provider-agnostic wrapper accepting any `LLMProvider` instance and calling `provider.generate(prompt)`.
- `main.py`: CLI entrypoint that loads `.env`, prompts for `gemini` or `ollama`, constructs the corresponding provider, and displays the generated answer.
- `test_client.py`: Unit tests using `FakeProvider` and mocks to verify `LLMClient`, `GeminiProvider`, and `OllamaProvider` without external API dependencies.

## 5. Setup & Installation
1. Install Ollama and pull `llama3.2`:
   ```bash
   ollama --version
   ollama pull llama3.2
   ```
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   - Copy `.env.example` to `.env`:
     ```env
     GEMINI_API_KEY="your_gemini_api_key_here"
     GEMINI_MODEL=gemini-3.8-flash
     OLLAMA_MODEL=llama3.2
     ```
   - Never commit `.env` or API keys to GitHub.

## 6. Running & Testing
Run unit tests:
```bash
python -m unittest test_client.py -v
pytest test_client.py -v
```

Run the interactive application:
```bash
python main.py
```

## 7. Verified Outputs
See [`outputs/test_and_run_output.txt`](outputs/test_and_run_output.txt) for verified `unittest`, `pytest`, and live local `ollama` (`llama3.2`) execution results. Live Gemini execution requires configuring a valid `GEMINI_API_KEY` in `.env`.
