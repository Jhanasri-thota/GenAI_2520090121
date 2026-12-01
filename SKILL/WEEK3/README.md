# Week 3 – LLM Monitoring with MongoDB

## 1. Objective
Extend the provider-agnostic LLM client from Week 2 to track input/output token usage, measure request latency, estimate hosted API costs, apply timeouts and exponential-backoff retries for transient failures, and persist every call outcome to **MongoDB**.

## 2. Technologies Used
- Python 3.12
- Google GenAI SDK (`google-genai`)
- Ollama (`llama3.2`) via `http://localhost:11434/api/generate`
- MongoDB Atlas / `pymongo`
- `requests`
- `python-dotenv`
- `unittest` / `pytest`

## 3. Project Structure
```text
WEEK3/
├── .env.example
├── .gitignore
├── llm_client.py
├── usage_logger.py
├── main.py
├── test_client.py
├── requirements.txt
├── README.md
└── outputs/
    └── test_and_run_output.txt
```

## 4. Architecture & Observability Features
- **`LLMResult` (`llm_client.py`)**: Dataclass returning `text`, `input_tokens`, and `output_tokens` uniformly across providers.
- **`GeminiProvider` (`llm_client.py`)**: Configurable `GEMINI_MODEL` (defaults to `gemini-2.5-flash`), configured with `HttpOptions(timeout=60000)` ms and `usage_metadata` token extraction.
- **`OllamaProvider` (`llm_client.py`)**: Configurable `OLLAMA_MODEL` (defaults to `llama3.2`), configured with `timeout=(5, 60)` seconds and `prompt_eval_count` / `eval_count` extraction.
- **`LLMClient` (`llm_client.py`)**:
  - Measures total `latency_ms` via `time.perf_counter()`.
  - Estimates hosted cost from `GEMINI_INPUT_PRICE_PER_MILLION` and `GEMINI_OUTPUT_PRICE_PER_MILLION` (`estimated_hosted_api_cost` for Gemini; `0.0` with `local_inference_cost_not_included` for Ollama).
  - Retries temporary failures (timeouts, connection errors, HTTP `408/429/500/502/503/504`, `timeout`/`unavailable`/`resourceexhausted`) up to 3 attempts with `1s` and `2s` delays.
  - Logs both `"success"` and `"failed"` calls via `UsageLogger`.
- **`UsageLogger` (`usage_logger.py`)**:
  - Connects to `MONGODB_URI` with `serverSelectionTimeoutMS=5000`, `connectTimeoutMS=5000`, `socketTimeoutMS=10000`, `retryWrites=True`, and checks connectivity with `admin.command("ping")`.
  - Writes UTC-timestamped documents into database `llm_monitoring`, collection `api_usage`, retrying failed writes up to 3 times (`2 ** attempt` backoff).

## 5. Setup & Configuration
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create `.env` from `.env.example` (never commit `.env`):
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   MONGODB_URI=mongodb+srv://<db_username>:<db_password>@<cluster-url>/?retryWrites=true&w=majority
   GEMINI_INPUT_PRICE_PER_MILLION=0
   GEMINI_OUTPUT_PRICE_PER_MILLION=0
   GEMINI_MODEL=gemini-2.5-flash
   OLLAMA_MODEL=llama3.2
   ```
3. In MongoDB Atlas:
   - Create a cluster (M0 free tier) and database user.
   - Add your current IP address in Network Access.
   - Copy the Python PyMongo connection string into `MONGODB_URI`.

## 6. Running & Testing
Run unit tests:
```bash
python -m unittest test_client.py -v
pytest test_client.py -v
```

Run the interactive application (requires `MONGODB_URI` in `.env`, plus `GEMINI_API_KEY` for Gemini or running Ollama for `llama3.2`):
```bash
python main.py
```

## 7. Verified Outputs
See [`outputs/test_and_run_output.txt`](outputs/test_and_run_output.txt) for full recorded evidence:

- **Unit Tests (`test_client.py`)**: `unittest` (9/9 passed) and `pytest` (9/9 passed).
- **Live Local Ollama Run**: `Ollama` (`llama3.2`) — `32` input tokens, `32` output tokens, `64` total tokens, `13561.39 ms` latency, `$0.00` hosted cost (`local_inference_cost_not_included`), `status: success`, `attempts: 1`.
- **Live Gemini & MongoDB Atlas Run**:
  - **Provider:** `Gemini`
  - **Model:** `gemini-3.5-flash-lite`
  - **Input tokens:** `11`
  - **Output tokens:** `648`
  - **Total tokens:** `659`
  - **Latency:** `3254.06 ms`
  - **Estimated cost:** `$0.00`
  - **Status:** `success`
  - **Attempts:** `1`
  - **MongoDB logging:** Successful (`llm_monitoring.api_usage`)
- **Failure Monitoring in MongoDB**: Failed Gemini requests (`404`, `503`, `504`) were also recorded in MongoDB (`llm_monitoring.api_usage`), verifying error observability across non-retryable (`404`) and transient (`503`, `504`) failures.

