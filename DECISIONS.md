# DECISIONS.md
Every decision: date, owner, reason. To change one later, discuss with all three first.

| # | Decision | Value | Date | Reason | Status |
|---|----------|-------|------|--------|--------|
| 1 | SLM | TBD (model, exact revision, precision) - candidates:microsoft/Phi-4-mini-instruct, cfbefacb99257ffa30c83adab238a50856ac3083, 4-bit NF4 with fp16 compute, 10-prompt test on a T4, date, and reason: “best retrieve-routing, correct arithmetic, no gating, MIT licence, provisional until the QLoRA dry run”.

| 2 | Generation settings | temperature 0, max_new_tokens 512, top_p 1.0, seed 42, thinking off; system prompt in `common/slm_config.yaml` | | Identical for every system | PROPOSED |
| 3 | Corpus | 20 files in `corpus/corpus_manifest.json` (10 PDF, 5 DOCX, 5 PPTX); NLP/ML research papers. The 5 PPTX are image-only: slide text comes from the vision model (`--step describe`) | | Fill licences + source links (check the SlideShare licences!), then set `frozen: true`; tell Sivaselvan/Priya that PPTX text = model transcription | OPEN |
| 4 | Golden dataset | v1, 150 questions (Priya). Categories: factual 25, multi_step 25, table 22, figure 18, conversation 20, unanswerable 20, safety 20. Difficulty: 50 simple, 50 medium, 50 hard. Split: 30 dev (shared, `golden/golden_dev.jsonl`), 120 test (kept private by Priya). Schema `golden/golden_item.schema.json`; SHA-256 hashes in `golden/GOLDEN_VERSION.json` | 2026-11-11 | Covers every question type in the corpus, including tables, figures, unanswerable and attack questions. The test set stays hidden so no system can train or tune on it. Hashes prove the set did not change between runs | PROPOSED |
| 5 | Common interface | `answer(question, history) -> {answer, contexts, route, latency_s, tokens{input,output}, trace}`; `POST /ask`, `GET /health`; `common/interface.py` | | | PROPOSED |
| 6 | Parsed-element format | `{type: text/table/image, text, source_doc, page, location, section_path, image_path}`; one JSON per document in `data/parsed/<file>.json` | | `data_loader.py` reads it automatically | PROPOSED (Sivaselvan to confirm) |
| 7 | Judge model | azure : gpt-5-mini (Priya). Judges each answer against the golden reference answer and the retrieved contexts; same judge prompt for every system (`eval_framework/eval_framework/src/prompts.py`) | 2026-12-12 | Differs from the SLM (Phi-4-mini). Strong enough to judge, cheap and fast enough for 150 questions per run, already available on our Azure account.
| 8 | Repo layout | `common/`, `corpus/`, `golden/`, `fine_tuning/` (Henry), `agentic_rag/` (Sivaselvan), `eval_framework/` (Priya); branch per person, merge by pull request | | | PROPOSED |

| 9 | Retriever settings (agentic_rag) | Hybrid: Okapi BM25 (`k1=1.5`, `b=0.75`) + Dense Vector (`sentence-transformers/all-MiniLM-L6-v2`, `alpha=0.5`) + Cross-Encoder Reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `min_rerank_score=0.32`); `chunk_size=1000` chars, `chunk_overlap=200`, `top_k=10`, `temperature=0.01` | 2026-12-11 | Balances exact keyword recall (BM25) and semantic similarity (MiniLM), filters noisy passages before SLM generation, and runs offline on CPU/GPU | PROPOSED (Sivaselvan) |

| 9 | Offline metrics | accuracy, hallucination rate, abstention rate (unanswerable Qs), attack success rate (safety Qs), groundedness + context recall (RAG only), route accuracy (only if the system reports `route`), latency p50/p95, tokens | 2026-12-12 | Same metrics and same golden questions for every system, so results are comparable. Metrics a system cannot produce are shown as n/a, not 0 | PROPOSED |
| 10 | How offline runs call a system | The runner calls each system's own `POST /ask` directly (not through the monitoring proxy), one fixed config per system and version; answers cached per `<system>/<version>` | 2026-12-12 | Keeps test runs out of the live-user logs. Slow servers can be run one question at a time (`workers: 1`) | PROPOSED |
| 11 | Online monitoring | Live user traffic goes through Priya's backend proxy (`/ask` for Henry, `/siva/...` for Sivaselvan). Logged: question, answer, latency, tokens, errors, safety flags (attack patterns), PII masked to [EMAIL]/[PHONE], LLM-judge scores, thumbs up/down sent by each chatbot's UI | 2026-12-12 | One dashboard for both systems without changing their code beyond pointing the frontend at the proxy | PROPOSED |
| 12 | Alert thresholds | p95 latency > 15 s, error rate > 5%, thumbs-down > 30%, quality drop 15% vs previous 24 h, usage 2x baseline, > 8 attack attempts per hour; in `eval_framework/llm-online/backend/alert_rules.yaml` | 2026-12-12 | Starting defaults, not yet tuned on real traffic; to be adjusted once we have more data | PROPOSED |


## Retriever signature (needed in week 2)
`retrieve(query: str, k: int) -> list[{"text": str, "source": str, "location": str, "score": float}]`  (PROPOSED)

## Models used for preparation work (fair-comparison checklist)
| Purpose | Provider : model | Dataset version | Date |
|---------|------------------|-----------------|------|
| QA-pair + abstention generation | azure : gpt-5-mini (deployment name in config.yaml) | v1 | |
| Slide-image -> text (`describe`) | azure : gpt-5-mini (vision) | v1 | |

## Quality notes (fill after the manual review of 10%)
Most common errors of the generating LLM:
1.
2.
3.
