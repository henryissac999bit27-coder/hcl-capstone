# Project B: AI-Pedia — Hybrid RAG Assistant (`agentic_rag/`)

**Owner:** Sivaselvan J  
**Capstone Context:** Part of the HCL Capstone repository comparing **Fine-Tuning (`fine_tuning/`)** vs **Hybrid RAG (`agentic_rag/`)** over the same 20-document AI/ML research corpus using **Phi-4 Mini Instruct** (4-bit quantized GGUF via `llama-cpp-python`).

---

## 1. What This Project Does (In Plain Terms)

When a user asks a question in the web UI, AI-Pedia does **not** let the language model guess from memory. Instead:

1. **Query Routing (`src/query_router.py`):** First checks whether the message is small talk (e.g., `"hi"`, `"thanks"` -> instant reply from `smalltalk_responses.json`), gibberish/noise, or completely off-topic (e.g., movies, cricket, recipes) using pattern guards, optional Gemini classification, and zero-shot semantic similarity (`all-MiniLM-L6-v2`). Irrelevant queries stop before document retrieval.
2. **Hybrid Document Retrieval (`src/retriever.py`):** Splits `.pdf`, `.docx`, `.pptx` (with Windows OCR fallback for image-only slides), `.txt`, and `.md` documents into `1000`-character chunks with `200`-character overlap (20%), then scores them using **both**:
   - **Okapi BM25 (`k1=1.5`, `b=0.75`)** for exact keyword and technical-term matching.
   - **Dense Vector Embeddings (`sentence-transformers/all-MiniLM-L6-v2`)** for semantic meaning matching (`hybrid_alpha=0.5`).
3. **Cross-Encoder Reranking (`src/retriever.py`):** Re-scores the top `50` hybrid candidates (`max(top_k * 5, 50)`) using `cross-encoder/ms-marco-MiniLM-L-6-v2`, filters out weak matches below `min_rerank_score=0.32`, and keeps the top `10` passages (`top_k=10`).
4. **Local Answer Generation (`src/generator.py`):** Sends only those grounded passages + recent conversation turns to local **Phi-4 Mini Instruct Q4_K_M GGUF** (`temperature=0.01`, `max_tokens=512`, `context_length=4096`) and streams tokens live to the browser.
5. **Web App & Persistence (`api.py`, `src/database.py`, `ui/`):** Includes user signup/login (`scrypt` password hashing + Bearer token sessions), per-user conversation history in SQLite (`ai_pedia.db`), live generation cancellation (`Stop` button), inline source preview (`/sources/view`), and `Like` / `Dislike` feedback.

---

## 2. Project Structure

```text
agentic_rag/
├── main.py                      # Entry point: starts FastAPI (uvicorn) and optional Cloudflare tunnel (--tunnel)
├── api.py                       # FastAPI backend server (auth, chats, /ask, /ask/stream SSE, /stop, /feedback, /sources)
├── config.yaml                  # Central configuration (models, chunking, BM25/reranker thresholds, file paths)
├── requirements.txt             # Python package dependencies
├── .env.example                 # Template for optional API keys (copy to .env locally; never commit .env)
├── .gitignore                   # Excludes .env, .venv, .cache, SQLite .db files, weights, and runtime logs
├── Dockerfile                   # Container image build recipe
├── .dockerignore                # Excludes caches, venv, and local artifacts from Docker context
├── start_offline.bat            # Windows one-click launcher for offline local mode (http://127.0.0.1:8000)
├── start_share.bat              # Windows one-click launcher with Cloudflare Quick Tunnel (--tunnel)
├── generate_qa.py               # CLI tool to generate stratified/random evaluation QA pairs
├── qa_pairs_filtered.json       # Pre-generated filtered QA evaluation dataset
├── henry_100.jsonl              # Shared 100-question evaluation subset
├── smalltalk_responses.json     # Instant canned replies for greetings and small talk
├── README.md                    # This documentation file
│
├── src/                         # Core Python modules
│   ├── __init__.py              # Marks src/ as a Python package
│   ├── config.py                # Loads .env + config.yaml and validates all parameters
│   ├── pipeline.py              # Main RAG orchestrator (routing -> cache -> retrieval -> generation -> citations)
│   ├── query_router.py          # Pre-retrieval router (smalltalk / irrelevant / rag)
│   ├── retriever.py             # Multi-format parser, 1000-char chunker, BM25 + MiniLM hybrid search & Cross-Encoder reranker
│   ├── generator.py             # Phi-4 GGUF loader (llama-cpp-python), prompt builder, SSE token streaming, cancel & token usage
│   ├── database.py              # Thread-safe SQLite manager (users, sessions, conversations, messages)
│   ├── doc_preview.py           # Safe path resolution and inline preview conversion for cited PDF/DOCX/PPTX files
│   ├── feedback.py              # Thread-safe JSON persistence helper for user feedback (feedback_store.json)
│   └── qa_dataset.py            # QA pair sampling and filtering engine used by generate_qa.py and /qa-dataset
│
├── ui/                          # Zero-build offline React frontend
│   ├── index.html               # HTML shell loading local React 18, ReactDOM, Babel, styles.css, and App.jsx
│   ├── App.jsx                  # Complete React UI (AuthScreen, sidebar, streaming chat, Stop, Sources, Feedback)
│   ├── styles.css               # UI layout, responsive styling, and message/source styling
│   └── vendor/                  # Vendored offline JS libraries (no internet/CDN needed)
│       ├── react.production.min.js
│       ├── react-dom.production.min.js
│       └── babel.min.js
│
├── knowledge_base/              # Source documents indexed at runtime
│   ├── vectorless_rag.md        # Overview markdown document
│   └── final-corpus/            # 20 AI/ML research files (10 PDF, 5 DOCX, 5 PPTX)
│
└── tests/                       # Automated unittest suite (47 unit tests)
    ├── test_config.py           # Config loading and validation tests
    ├── test_retriever.py        # BM25, dense vector, hybrid fusion, reranker, and corpus reader tests
    ├── test_pipeline.py         # End-to-end pipeline, abstention, and dominant-page citation tests
    ├── test_generator.py        # Prompt formatting, turn limits, cancellation, and GGUF loading tests
    ├── test_feedback.py         # /ask, /feedback, /stop, and UI route tests
    └── test_features.py         # Auth/DB, query router, answer cache, QA dataset, SSE streaming & source preview tests
```

---

## 3. End-to-End Execution Flow (Which File Runs When)

1. **Startup:** `start_offline.bat` (or `python main.py`) runs **`main.py`** -> launches `uvicorn` serving **`api.py`**.
2. **Initialization:** `api.py` runs `lifespan()`, which calls **`src/config.py`** (reads `.env` and `config.yaml`) and **`src/database.py`** (creates `ai_pedia.db` tables if missing), then starts background `warmup_models()` to preload chunks/embeddings/reranker (**`src/retriever.py`**) and Phi-4 GGUF (**`src/generator.py`**).
3. **Browser UI:** Opening `http://127.0.0.1:8000` serves **`ui/index.html`**, **`ui/styles.css`**, offline **`ui/vendor/*.js`**, and **`ui/App.jsx`**. Users sign up/login via `/auth/*` and load chat history via `GET /conversations`.
4. **Question Answering (`POST /ask/stream`):**
   - **`api.py`** validates the session token (`src/database.py`), loads conversation history, and calls `answer_question_stream()` in **`src/pipeline.py`**.
   - **`src/pipeline.py`** runs **`src/query_router.py`** -> checks `.cache/answer_cache.json` -> runs hybrid search & reranking via **`src/retriever.py`** -> streams tokens from Phi-4 via **`src/generator.py`**.
   - **`api.py`** streams SSE events (`sources`, `token`, `done`) to **`ui/App.jsx`** and persists the turn to SQLite (**`src/database.py`**) and **`src/feedback.py`**.

---

## 4. What Each File Does (Detailed Reference)

### Root Files
- **`main.py`**: Parses `--tunnel` (or `AI_PEDIA_TUNNEL=1`), starts `cloudflared` when requested to print a `*.trycloudflare.com` URL, and runs `uvicorn.run("api:app", host="127.0.0.1", port=8000)`.
- **`api.py`**: FastAPI application defining `/health`, `/client-config`, `/auth/signup`, `/auth/login`, `/auth/me`, `/auth/logout`, `/conversations` (GET/POST/DELETE), `/ask`, `/ask/stream`, `/stop`, `/feedback`, `/sources/view`, `/sources/download`, `/qa-dataset`, and static mounting of `ui/`.
- **`config.yaml`**: Configures `model`, `model_file`, `context_length: 4096`, `n_gpu_layers: 0`, `temperature: 0.01`, `max_tokens: 512`, `top_k: 10`, `chunk_size: 1000`, `chunk_overlap: 200`, `embedding_model`, `rerank_model`, `min_rerank_score: 0.32`, `hybrid_alpha: 0.5`, `bm25_k1: 1.5`, `bm25_b: 0.75`, and runtime paths.
- **`requirements.txt`**: Lists runtime dependencies (`fastapi`, `uvicorn`, `numpy`, `PyYAML`, `pypdf`, `python-docx`, `python-pptx`, `scikit-learn`, `sentence-transformers`, `transformers`, `huggingface-hub`, `llama-cpp-python==0.3.18`, `fpdf2`).
- **`smalltalk_responses.json`**: Normalized mapping of greeting/smalltalk phrases to immediate responses.
- **`generate_qa.py`**: Standalone script (`python generate_qa.py --count 100 --seed 42`) calling `src/qa_dataset.py` to build `qa_pairs_filtered.json`.
- **`start_offline.bat` / `start_share.bat`**: Windows batch wrappers launching `.venv\Scripts\python.exe main.py` (offline) or `main.py --tunnel` (public link).
- **`Dockerfile` / `.dockerignore`**: Builds a container image running `python main.py` on port `8000`.

### `src/` Modules
- **`src/config.py`**: Loads `.env` without overwriting existing env vars, parses `config.yaml`, validates types/ranges (`alpha` in `[0, 1]`, `min_rerank_score` in `[0, 1]`, `chunk_overlap < chunk_size`, `retrieval_mode == 'hybrid'`), and resolves paths.
- **`src/query_router.py`**: Classifies each query into `smalltalk`, `irrelevant`, or `rag` before retrieval using smalltalk exact/prefix matching, `is_gibberish_or_noise()`, follow-up pattern detection, `OFF_TOPIC_PATTERNS`, optional `GEMINI_API_KEY` classification (`classify_query_with_gemini`), and `SentenceTransformer` prototype similarity (`classify_query_semantically`).
- **`src/retriever.py`**: Extracts text with page/slide metadata from PDF (`pypdf`), DOCX (`python-docx`), PPTX (`python-pptx` + WinRT OCR fallback via PowerShell on Windows for image-only slides), TXT, and MD; splits into overlapping chunks; builds `BM25Index`; encodes/caches dense embeddings (`.npy` in `.cache/`, falling back to `SklearnVectorModel` TF-IDF if needed); fuses scores via linear normalization or RRF; and reranks with `CrossEncoder` + sigmoid thresholding.
- **`src/generator.py`**: Downloads/loads the GGUF model once under `GGUF_MODEL_LOCK`, formats Phi-4 chat prompts trimming oldest turns/tail passages to fit `context_length`, streams or completes answers with cancellation checks (`ACTIVE_CANCELLATIONS`), completes cut-off sentences cleanly, and returns token usage counts.
- **`src/pipeline.py`**: Coordinates `answer_question()` and `answer_question_stream()`, maintains thread-safe `.cache/answer_cache.json`, deduplicates retrieved chunks to the highest-scoring page per source (`summarize_sources_by_dominant_page()`), and handles conversation-only follow-ups.
- **`src/database.py`**: Manages SQLite (`ai_pedia.db` with WAL mode & `DB_LOCK`): user registration/authentication (`hash_password` with `scrypt`), 30-day session tokens, conversation CRUD, message storage with JSON-serialized sources, and feedback updates.
- **`src/doc_preview.py`**: Blocks path traversal outside `knowledge_base_path` (`resolve_source_path`) and serves PDFs directly or renders `.docx`/`.pptx`/text previews safely on click.
- **`src/feedback.py`**: Atomically reads/writes like/dislike feedback entries to `feedback_store.json`.
- **`src/qa_dataset.py`**: Samples corpus chunks into stratified and random QA pairs (`qa_pairs_filtered.json`).

### `ui/` Frontend
- **`ui/index.html`**: Serves the app container and loads local `ui/vendor/` scripts (`react.production.min.js`, `react-dom.production.min.js`, `babel.min.js`) so the app works completely offline without Node.js or CDNs.
- **`ui/App.jsx`**: Implements authentication (`AuthScreen`), conversation sidebar, live streaming chat messages, inline source drawer/links, `Stop` cancellation button, and `Like`/`Dislike` feedback buttons.
- **`ui/styles.css`**: Styling for sidebar, chat cards, citations, auth screen, and responsive mobile layout.

---

## 5. Setup & Running Instructions

From inside `agentic_rag/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

*(Optional)* Add `GEMINI_API_KEY=...` inside `.env` to enable the Gemini pre-retrieval relevance check; without it, the local semantic router runs fully offline.

### Offline Local Mode
```powershell
python main.py
```
Or double-click `start_offline.bat` on Windows, then open **http://127.0.0.1:8000**.

> **Model Weights Notice:** Large model files (`.gguf`, `.safetensors`, `.bin`) are not stored in Git. On first launch/query, `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf` (~2.49 GB) and the MiniLM embedding/reranker models download once from Hugging Face into `~/.cache/huggingface`, after which everything runs 100% offline.

### Public Share Mode (Cloudflare Tunnel)
```powershell
python main.py --tunnel
```
Or run `start_share.bat` (requires `cloudflared`).

### Run Automated Tests
```powershell
python -m unittest discover -s tests -v
```

---

## 6. Verification Results & Known Limits

- **Unit Test Suite Result:** **`47 / 47` tests passing** (`python -m unittest discover -s tests -v`, verified inside `agentic_rag/`).
- **Runtime Artifacts Excluded from Git:** `.env`, `.venv/`, `.cache/` (embeddings/passage/answer caches), `ai_pedia.db`, `feedback_store.json`, and downloaded Hugging Face weights are intentionally excluded via `.gitignore` and generated automatically at runtime.
- **Known Limits:**
  - Image-only `.pptx` OCR fallback in `src/retriever.py` relies on Windows WinRT OCR (`Windows.Media.Ocr`) when executed on Windows; on Linux/Docker containers, slides without embedded text/notes fall back to filename metadata unless pre-parsed.
  - Running with CPU-only config (`n_gpu_layers: 0`) produces slower token generation than GPU (`n_gpu_layers: -1`).
  - Shared team benchmark evaluation via `eval_framework/` against `golden/henry_100.jsonl` will be added after running against Priya's evaluation harness.
