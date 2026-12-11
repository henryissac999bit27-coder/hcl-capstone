# DECISIONS.md
Every decision: date, owner, reason. To change one later, discuss with all three first.

| # | Decision | Value | Date | Reason | Status |
|---|----------|-------|------|--------|--------|
| 1 | SLM | TBD (model, exact revision, precision) - candidates:microsoft/Phi-4-mini-instruct, cfbefacb99257ffa30c83adab238a50856ac3083, 4-bit NF4 with fp16 compute, 10-prompt test on a T4, date, and reason: “best retrieve-routing, correct arithmetic, no gating, MIT licence, provisional until the QLoRA dry run”.

| 2 | Generation settings | temperature 0, max_new_tokens 512, top_p 1.0, seed 42, thinking off; system prompt in `common/slm_config.yaml` | | Identical for every system | PROPOSED |
| 3 | Corpus | 20 files in `corpus/corpus_manifest.json` (10 PDF, 5 DOCX, 5 PPTX); NLP/ML research papers. The 5 PPTX are image-only: slide text comes from the vision model (`--step describe`) | | Fill licences + source links (check the SlideShare licences!), then set `frozen: true`; tell Sivaselvan/Priya that PPTX text = model transcription | OPEN |
| 4 | Golden dataset | schema/taxonomy per guide 3.4 (Priya) | | | OPEN |
| 5 | Common interface | `answer(question, history) -> {answer, contexts, route, latency_s, tokens{input,output}, trace}`; `POST /ask`, `GET /health`; `common/interface.py` | | | PROPOSED |
| 6 | Parsed-element format | `{type: text/table/image, text, source_doc, page, location, section_path, image_path}`; one JSON per document in `data/parsed/<file>.json` | | `data_loader.py` reads it automatically | PROPOSED (Sivaselvan to confirm) |
| 7 | Judge model | TBD (Priya) - must differ from the SLM | | | OPEN |
| 8 | Repo layout | `common/`, `corpus/`, `golden/`, `fine_tuning/` (Henry), `agentic_rag/` (Sivaselvan), `eval_framework/` (Priya); branch per person, merge by pull request | | | PROPOSED |
| 9 | Retriever settings (agentic_rag) | Hybrid: Okapi BM25 (`k1=1.5`, `b=0.75`) + Dense Vector (`sentence-transformers/all-MiniLM-L6-v2`, `alpha=0.5`) + Cross-Encoder Reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `min_rerank_score=0.32`); `chunk_size=1000` chars, `chunk_overlap=200`, `top_k=10`, `temperature=0.01` | 2026-12-11 | Balances exact keyword recall (BM25) and semantic similarity (MiniLM), filters noisy passages before SLM generation, and runs offline on CPU/GPU | PROPOSED (Sivaselvan) |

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
