import hashlib
import json
import os
from pathlib import Path
import threading
import uuid

from src.generator import (
    GenerationStoppedError,
    estimate_tokens,
    generate_answer_stream,
    generate_answer_with_usage,
    register_request,
    unregister_request,
)
from src.query_router import normalize_query_key, route_query
from src.retriever import load_passages, retrieve

ANSWER_CACHE_LOCK = threading.Lock()


def answer_cache_key(question: str, retrieval_mode: str, history: list[dict] | None) -> str:
    norm_q = normalize_query_key(question)
    prev = ""
    if history:
        tail = [f"{t.get('role','')}:{t.get('content','')}" for t in history[-2:] if isinstance(t, dict)]
        prev = "|".join(tail)
    raw = f"v4::{retrieval_mode}::{norm_q}::{prev}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def summarize_sources_by_dominant_page(results: list) -> list[dict]:
    """Deduplicate sources per document, choosing the page holding the most matching content."""
    if not results:
        return []

    by_source: dict[str, dict] = {}
    for rank_idx, result in enumerate(results):
        src = result.source
        page = getattr(result, "page_number", None)
        score = float(getattr(result, "score", 0.0) or 0.0)
        text_len = len(getattr(result, "text", "") or "")
        entry = by_source.setdefault(
            src,
            {"first_rank": rank_idx, "pages": {}},
        )
        page_bucket = entry["pages"].setdefault(
            page,
            {
                "score_sum": 0.0,
                "char_count": 0,
                "top_score": -1.0,
                "best_result": result,
            },
        )
        page_bucket["score_sum"] += score
        page_bucket["char_count"] += text_len
        if score > page_bucket["top_score"]:
            page_bucket["top_score"] = score
            page_bucket["best_result"] = result

    ordered_sources = sorted(by_source.items(), key=lambda item: item[1]["first_rank"])
    summarized: list[dict] = []
    for citation_idx, (source_name, info) in enumerate(ordered_sources, start=1):
        best_page_data = max(
            info["pages"].values(),
            key=lambda bucket: (
                round(bucket["score_sum"], 6),
                bucket["char_count"],
                bucket["top_score"],
            ),
        )
        chosen = best_page_data["best_result"]
        summarized.append(
            {
                "citation": citation_idx,
                "source": chosen.source,
                "passage": chosen.chunk_index,
                "page_number": getattr(chosen, "page_number", None),
                "score": round(chosen.score, 4),
                "bm25_score": round(chosen.bm25_score, 4) if chosen.bm25_score is not None else None,
                "vector_score": round(chosen.vector_score, 4) if chosen.vector_score is not None else None,
                "text": chosen.text,
            }
        )
    return summarized


def read_cached_answer(cache_dir: str | None, cache_key: str) -> dict | None:
    if not cache_dir:
        return None
    cache_file = Path(cache_dir) / "answer_cache.json"
    if not cache_file.is_file():
        return None
    with ANSWER_CACHE_LOCK:
        try:
            store = json.loads(cache_file.read_text(encoding="utf-8"))
            entry = store.get(cache_key)
            if not isinstance(entry, dict):
                return None
            result = dict(entry)
            usage = result.get("usage")
            if (not isinstance(usage, dict) or int(usage.get("total_tokens") or 0) <= 0) and result.get("answer"):
                source_text = " ".join(str(s.get("text", "")) for s in result.get("sources", []))
                prompt_toks = estimate_tokens(source_text)
                completion_toks = estimate_tokens(str(result["answer"]))
                result["usage"] = {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": completion_toks,
                    "total_tokens": prompt_toks + completion_toks,
                }
            return result
        except (OSError, ValueError, TypeError):
            return None


def write_cached_answer(
    cache_dir: str | None,
    cache_key: str,
    answer: str,
    sources: list[dict],
    retrieval_mode: str,
    usage: dict | None = None,
) -> None:
    if not cache_dir or not answer:
        return
    cache_file = Path(cache_dir) / "answer_cache.json"
    with ANSWER_CACHE_LOCK:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            store = {}
            if cache_file.is_file():
                try:
                    loaded = json.loads(cache_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        store = loaded
                except (OSError, ValueError):
                    store = {}
            store[cache_key] = {
                "answer": answer,
                "sources": sources,
                "retrieval_mode": retrieval_mode,
                "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
            tmp = cache_file.with_name(f".{cache_file.name}.{uuid.uuid4().hex}.tmp")
            tmp.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cache_file)
        except OSError:
            pass


def has_prior_user_turns(history: list[dict] | None) -> bool:
    return any(
        isinstance(turn, dict) and turn.get("role") == "user" and str(turn.get("content", "")).strip()
        for turn in (history or [])
    )


def answer_question(
    question,
    config,
    top_k=None,
    retrieve_only=False,
    mode=None,
    alpha=None,
    history=None,
    request_id=None,
):
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    cancel_event = register_request(request_id)
    try:
        route_kind, canned_reply = route_query(
            question,
            smalltalk_path=config.get("smalltalk_path"),
            history=history,
            use_gemini=bool(config.get("use_gemini_router", False)),
            gemini_model=str(config.get("gemini_router_model", "gemini-2.0-flash")),
            embedding_model=config.get("embedding_model"),
        )
        if route_kind != "rag" and canned_reply is not None:
            return {
                "message_id": str(uuid.uuid4()),
                "question": question,
                "answer": canned_reply,
                "stopped": False,
                "retrieval_mode": route_kind,
                "sources": [],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        cache_dir = str(config["cache_dir"]) if config.get("cache_dir") else None
        retrieval_mode = (mode or config.get("retrieval_mode", "hybrid")).lower().strip()
        cache_key = answer_cache_key(question, retrieval_mode, history)
        if not retrieve_only:
            cached = read_cached_answer(cache_dir, cache_key)
            if cached is not None:
                return {
                    "message_id": str(uuid.uuid4()),
                    "question": question,
                    "answer": cached["answer"],
                    "stopped": False,
                    "retrieval_mode": cached.get("retrieval_mode", retrieval_mode),
                    "sources": cached.get("sources", []),
                    "usage": cached.get(
                        "usage",
                        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    ),
                }

        chunk_size = int(config.get("chunk_size") or config.get("chunk_size_words", 1000))
        chunk_overlap = int(config.get("chunk_overlap", round(chunk_size * 0.2)))
        passages = load_passages(
            str(config["knowledge_base_path"]),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            cache_dir=cache_dir,
        )

        hybrid_alpha = alpha if alpha is not None else float(config.get("hybrid_alpha", 0.5))

        results = retrieve(
            question,
            passages,
            top_k=top_k if top_k is not None else config["top_k"],
            model_name=config["embedding_model"],
            mode=retrieval_mode,
            alpha=hybrid_alpha,
            k1=float(config.get("bm25_k1", 1.5)),
            b=float(config.get("bm25_b", 0.75)),
            cache_dir=cache_dir,
            rerank_model=config.get("rerank_model"),
            use_reranker=bool(config.get("use_reranker", True)),
            min_rerank_score=float(config.get("min_rerank_score", 0.32)),
        )

        sources = summarize_sources_by_dominant_page(results)

        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        if not results and not has_prior_user_turns(history):
            answer = "I could not find relevant passages in the AI knowledge base."
            stopped = False
        elif retrieve_only:
            answer = "Retrieval-only mode; no language model was called."
            stopped = False
        else:
            use_conv_only = not results
            try:
                answer, usage = generate_answer_with_usage(
                    question,
                    results,
                    config,
                    history=history,
                    cancel_event=cancel_event,
                    conversation_only=use_conv_only,
                )
                stopped = False
                if not use_conv_only:
                    write_cached_answer(
                        cache_dir, cache_key, answer, sources, retrieval_mode, usage=usage
                    )
            except GenerationStoppedError:
                answer = "Generation stopped."
                stopped = True

        return {
            "message_id": str(uuid.uuid4()),
            "question": question,
            "answer": answer,
            "stopped": stopped,
            "retrieval_mode": retrieval_mode,
            "sources": sources,
            "usage": usage,
        }
    finally:
        unregister_request(request_id)


def answer_question_stream(
    question,
    config,
    top_k=None,
    mode=None,
    alpha=None,
    history=None,
    request_id=None,
):
    """Run fast hybrid retrieval then yield SSE-ready dicts as tokens arrive."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    cancel_event = register_request(request_id)
    message_id = str(uuid.uuid4())
    try:
        route_kind, canned_reply = route_query(
            question,
            smalltalk_path=config.get("smalltalk_path"),
            history=history,
            use_gemini=bool(config.get("use_gemini_router", False)),
            gemini_model=str(config.get("gemini_router_model", "gemini-2.0-flash")),
            embedding_model=config.get("embedding_model"),
        )
        if route_kind != "rag" and canned_reply is not None:
            yield {"type": "token", "text": canned_reply}
            yield {
                "type": "done",
                "message_id": message_id,
                "question": question,
                "answer": canned_reply,
                "stopped": False,
                "retrieval_mode": route_kind,
                "sources": [],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
            return

        cache_dir = str(config["cache_dir"]) if config.get("cache_dir") else None
        retrieval_mode = (mode or config.get("retrieval_mode", "hybrid")).lower().strip()
        cache_key = answer_cache_key(question, retrieval_mode, history)
        cached = read_cached_answer(cache_dir, cache_key)
        if cached is not None:
            yield {
                "type": "sources",
                "message_id": message_id,
                "retrieval_mode": cached.get("retrieval_mode", retrieval_mode),
                "sources": cached.get("sources", []),
            }
            yield {"type": "token", "text": cached["answer"]}
            yield {
                "type": "done",
                "message_id": message_id,
                "question": question,
                "answer": cached["answer"],
                "stopped": False,
                "retrieval_mode": cached.get("retrieval_mode", retrieval_mode),
                "sources": cached.get("sources", []),
                "usage": cached.get(
                    "usage",
                    {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                ),
            }
            return

        chunk_size = int(config.get("chunk_size") or config.get("chunk_size_words", 1000))
        chunk_overlap = int(config.get("chunk_overlap", round(chunk_size * 0.2)))
        passages = load_passages(
            str(config["knowledge_base_path"]),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            cache_dir=cache_dir,
        )

        hybrid_alpha = alpha if alpha is not None else float(config.get("hybrid_alpha", 0.5))

        results = retrieve(
            question,
            passages,
            top_k=top_k if top_k is not None else config["top_k"],
            model_name=config["embedding_model"],
            mode=retrieval_mode,
            alpha=hybrid_alpha,
            k1=float(config.get("bm25_k1", 1.5)),
            b=float(config.get("bm25_b", 0.75)),
            cache_dir=cache_dir,
            rerank_model=config.get("rerank_model"),
            use_reranker=bool(config.get("use_reranker", True)),
            min_rerank_score=float(config.get("min_rerank_score", 0.32)),
        )

        sources = summarize_sources_by_dominant_page(results)

        yield {
            "type": "sources",
            "message_id": message_id,
            "retrieval_mode": retrieval_mode,
            "sources": sources,
        }

        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        if not results and not has_prior_user_turns(history):
            answer = "I could not find relevant passages in the AI knowledge base."
            stopped = False
            yield {"type": "token", "text": answer}
        else:
            use_conv_only = not results
            collected = []
            stopped = False
            try:
                for token in generate_answer_stream(
                    question,
                    results,
                    config,
                    history=history,
                    cancel_event=cancel_event,
                    usage_out=usage,
                    conversation_only=use_conv_only,
                ):
                    collected.append(token)
                    yield {"type": "token", "text": token}
                answer = "".join(collected).strip()
                if answer and not use_conv_only:
                    write_cached_answer(
                        cache_dir, cache_key, answer, sources, retrieval_mode, usage=usage
                    )
            except GenerationStoppedError:
                partial = "".join(collected).strip()
                answer = f"{partial}\n\n[Generation stopped.]".strip() if partial else "Generation stopped."
                stopped = True

        yield {
            "type": "done",
            "message_id": message_id,
            "question": question,
            "answer": answer,
            "stopped": stopped,
            "retrieval_mode": retrieval_mode,
            "sources": sources,
            "usage": usage,
        }
    finally:
        unregister_request(request_id)
