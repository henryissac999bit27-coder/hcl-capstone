from functools import lru_cache
import os
import threading


SYSTEM_PROMPT = (
    "You are AI-Pedia, a helpful AI knowledge assistant. Answer concisely and "
    "clearly using ONLY facts explicitly stated in the provided source passages "
    "and conversation history—never use outside memory or guess missing numbers, "
    "formulas, units, or metrics. Write in clean natural prose without inline citation numbers such as [1] or [2]; "
    "relevant source documents are displayed separately. Always finish with complete sentences and never stop "
    "mid-sentence. If the passages do not explicitly contain the requested "
    "formula, value, or information, say so clearly. For greetings or smalltalk, "
    "reply briefly and politely. Do not invent facts."
)

CONVERSATION_SYSTEM_PROMPT = (
    "You are AI-Pedia, an assistant strictly limited to the AI knowledge base "
    "and the current conversation history. No knowledge-base passages matched "
    "this message. ONLY answer if the user is asking about this conversation "
    "(such as earlier questions, topics discussed, previous answers, or "
    "summarizing or continuing the chat). For any other question or general "
    "world knowledge, NEVER answer from outside knowledge and reply ONLY with: "
    "I could not find relevant passages in the AI knowledge base. "
    "Always finish with complete sentences."
)

NO_PASSAGES_REPLY = "I could not find relevant passages in the AI knowledge base."

ACTIVE_CANCELLATIONS: dict[str, threading.Event] = {}
CANCELLATION_LOCK = threading.Lock()
GGUF_MODEL_LOCK = threading.Lock()


class GenerationStoppedError(Exception):
    """Raised when the user stops answer generation mid-request."""


def register_request(request_id: str | None) -> threading.Event:
    """Register a cancellation event for an in-flight generation request."""
    event = threading.Event()
    if request_id:
        with CANCELLATION_LOCK:
            ACTIVE_CANCELLATIONS[request_id] = event
    return event


def cancel_generation(request_id: str) -> bool:
    """Signal an active generation request to stop immediately."""
    with CANCELLATION_LOCK:
        event = ACTIVE_CANCELLATIONS.get(request_id)
        if event is not None:
            event.set()
            return True
    return False


def unregister_request(request_id: str | None) -> None:
    """Remove a completed or cancelled request from the active registry."""
    if request_id:
        with CANCELLATION_LOCK:
            ACTIVE_CANCELLATIONS.pop(request_id, None)


def compact_passage_for_prompt(text: str, question: str, max_words: int = 240) -> str:
    """Keep the most query-relevant sentences within max_words for CPU prefill."""
    words = text.split()
    if len(words) <= max_words:
        return text

    q_terms = {w.casefold().strip(".,?!:;()") for w in question.split() if len(w) > 2}
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]
    if len(sentences) <= 1 or not q_terms:
        return " ".join(words[:max_words])

    scored = []
    for idx, sent in enumerate(sentences):
        sent_words = {w.casefold().strip(".,?!:;()") for w in sent.split()}
        overlap = len(q_terms & sent_words)
        scored.append((overlap, -idx, sent))
    scored.sort(reverse=True)

    picked = []
    total_words = 0
    for item in scored:
        sent = item[2]
        s_words = sent.split()
        if total_words + len(s_words) > max_words and picked:
            break
        picked.append(sent)
        total_words += len(s_words)
    return ". ".join(picked) if picked else " ".join(words[:max_words])


def build_messages(question, results, history=None, conversation_only: bool = False):
    """Build the chat messages with recent turns, retrieved evidence, and query."""
    system_prompt = CONVERSATION_SYSTEM_PROMPT if conversation_only else SYSTEM_PROMPT
    messages = [{"role": "system", "content": system_prompt}]
    recent_turns = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in (history or [])[-20:]
        if isinstance(turn, dict)
        and turn.get("role") in {"user", "assistant"}
        and isinstance(turn.get("content"), str)
    ]
    messages.extend(recent_turns)

    if conversation_only:
        prior_questions = [
            turn["content"] for turn in recent_turns if turn["role"] == "user"
        ]
        numbered = "\n".join(
            f"{idx}. {q_text}" for idx, q_text in enumerate(prior_questions, start=1)
        )
        content = (
            f"Prior user questions in chronological order (1 = first, {len(prior_questions)} = most recent):\n"
            f"{numbered or 'None.'}\n\n"
            f"Current question: {question}"
        )
    else:
        context = "\n\n".join(
            f"[{index}] Source: {result.source} (passage {result.chunk_index})\n"
            f"{compact_passage_for_prompt(result.text, question)}"
            for index, result in enumerate(results, start=1)
        )
        content = (
            f"Relevant source passages:\n{context or 'No relevant passages found.'}"
            f"\n\nCurrent question: {question}"
        )

    messages.append({"role": "user", "content": content})
    return messages


def format_phi4_prompt(messages: list[dict]) -> str:
    """Format chat messages into Phi-4 Mini's native instruction prompt."""
    parts = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        parts.append(f"<|{role}|>\n{content}<|end|>")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


@lru_cache(maxsize=1)
def cached_load_gguf_model(model_repo, model_file, revision, context_length, n_gpu_layers):
    try:
        import huggingface_hub
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama
    except ImportError as error:
        raise RuntimeError(
            "Quantized Phi-4 Mini needs 'llama-cpp-python' and 'huggingface-hub'. "
            "Install them with: pip install llama-cpp-python "
            "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu "
            f"(Details: {error})"
        ) from error

    cache_lookup = getattr(huggingface_hub, "try_to_load_from_cache", None)
    cached_path = (
        cache_lookup(repo_id=model_repo, filename=model_file, revision=revision)
        if callable(cache_lookup)
        else None
    )
    if isinstance(cached_path, str) and os.path.isfile(cached_path):
        model_path = cached_path
    else:
        model_path = hf_hub_download(
            repo_id=model_repo,
            filename=model_file,
            revision=revision,
        )
    logical_cores = os.cpu_count() or 2
    n_threads = (
        2
        if logical_cores == 2
        else (max(1, logical_cores // 2) if logical_cores >= 4 else max(1, logical_cores))
    )
    return Llama(
        model_path=model_path,
        n_ctx=context_length,
        n_threads=n_threads,
        n_batch=512,
        n_gpu_layers=n_gpu_layers,
        use_mmap=True,
        verbose=False,
    )


def load_gguf_model(model_repo, model_file, revision, context_length, n_gpu_layers):
    """Serialize concurrent GGUF model downloads and loads across threads."""
    with GGUF_MODEL_LOCK:
        return cached_load_gguf_model(
            model_repo,
            model_file,
            revision,
            context_length,
            n_gpu_layers,
        )


load_gguf_model.cache_clear = cached_load_gguf_model.cache_clear


def estimate_tokens(text: str, llm=None) -> int:
    """Count tokens using the loaded llama.cpp tokenizer when available, else estimate."""
    if not text:
        return 0
    tokenize_fn = getattr(llm, "tokenize", None)
    if callable(tokenize_fn):
        try:
            tokens = tokenize_fn(text.encode("utf-8"), add_bos=False)
            if isinstance(tokens, (list, tuple)):
                return len(tokens)
        except Exception:
            pass
    return max(1, round(len(text.split()) * 1.3))


def build_usage(raw_usage, prompt_text: str, answer_text: str, llm=None) -> dict:
    """Normalize token usage dictionary with prompt, completion, and total counts."""
    prompt_toks = 0
    completion_toks = 0
    total_toks = 0
    if isinstance(raw_usage, dict):
        prompt_toks = int(raw_usage.get("prompt_tokens") or 0)
        completion_toks = int(raw_usage.get("completion_tokens") or 0)
        total_toks = int(raw_usage.get("total_tokens") or 0)
    if prompt_toks <= 0 and prompt_text:
        prompt_toks = estimate_tokens(prompt_text, llm=llm)
        total_toks = 0
    if completion_toks <= 0 and answer_text:
        completion_toks = estimate_tokens(answer_text, llm=llm)
        total_toks = 0
    if total_toks <= 0:
        total_toks = prompt_toks + completion_toks
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": completion_toks,
        "total_tokens": total_toks,
    }


def build_prompt_fitting_context(
    question: str,
    results,
    history: list[dict] | None,
    context_length: int,
    max_tokens: int,
    llm=None,
    conversation_only: bool = False,
) -> str:
    """Build a Phi-4 prompt, trimming oldest history turns and excess tail passages if needed."""
    recent = list(history or [])[-20:]
    trimmed_results = list(results or [])
    budget = max(256, int(context_length) - int(max_tokens) - 16)
    while True:
        prompt = format_phi4_prompt(
            build_messages(question, trimmed_results, recent, conversation_only=conversation_only)
        )
        if estimate_tokens(prompt, llm=llm) <= budget:
            return prompt
        if recent:
            recent = recent[2:] if len(recent) > 2 else []
        elif len(trimmed_results) > 1:
            trimmed_results.pop()
        else:
            return prompt


def prepare_completion(
    question,
    results,
    config,
    history=None,
    cancel_event=None,
    stream=False,
    conversation_only: bool = False,
):
    """Load GGUF model, build context-fitted prompt, and prepare completion kwargs."""
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationStoppedError("Generation stopped by user.")

    model_repo = config["model"]
    model_file = config["model_file"]
    revision = config.get("model_revision", "main")
    context_length = int(config.get("context_length", 4096))
    n_gpu_layers = int(config.get("n_gpu_layers", 0))

    llm = load_gguf_model(
        model_repo,
        model_file,
        revision,
        context_length,
        n_gpu_layers,
    )
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationStoppedError("Generation stopped by user.")

    prompt = build_prompt_fitting_context(
        question,
        results,
        history,
        context_length=context_length,
        max_tokens=int(config["max_tokens"]),
        llm=llm,
        conversation_only=conversation_only,
    )

    completion_kwargs = {
        "prompt": prompt,
        "max_tokens": config["max_tokens"],
        "temperature": config["temperature"],
        "stop": ["<|end|>", "<|endoftext|>", "<|user|>"],
    }
    if stream:
        completion_kwargs["stream"] = True

    if cancel_event is not None:
        try:
            from llama_cpp import StoppingCriteriaList

            def should_stop(input_ids, logits):
                return cancel_event.is_set()

            completion_kwargs["stopping_criteria"] = StoppingCriteriaList([should_stop])
        except (ImportError, RuntimeError, OSError):
            pass

    return llm, prompt, completion_kwargs


def is_refusal_prefix(text: str) -> bool:
    return text.lstrip().casefold().startswith("i could not find")


def trim_refusal_followup(text: str) -> str:
    """When conversation-only mode refuses, drop any extra general-knowledge continuation."""
    if is_refusal_prefix(text):
        return NO_PASSAGES_REPLY
    return text


def ends_with_complete_sentence(text: str) -> bool:
    stripped = (text or "").rstrip()
    return bool(stripped) and stripped[-1] in ".!?\"')`"


def stream_sentence_completion(llm, prompt: str, partial_answer: str, temperature: float, cancel_event=None):
    """Finish an interrupted final sentence when generation hit max_tokens mid-sentence."""
    cont_kwargs = {
        "prompt": f"{prompt}{partial_answer}",
        "max_tokens": 96,
        "temperature": temperature,
        "stop": ["<|end|>", "<|endoftext|>", "<|user|>", "\n\n"],
        "stream": True,
    }
    buf = ""
    for chunk in llm.create_completion(**cont_kwargs):
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationStoppedError("Generation stopped by user.")
        token = chunk["choices"][0].get("text", "")
        if not token:
            continue
        buf += token
        end_match = None
        for idx, ch in enumerate(buf):
            if ch in ".!?":
                end_match = idx + 1
                break
        if end_match is not None:
            yield buf[:end_match]
            return
        if len(buf) >= 24:
            yield buf
            buf = ""
    if buf:
        yield buf


def generate_answer_with_usage(
    question,
    results,
    config,
    history=None,
    cancel_event=None,
    conversation_only: bool = False,
):
    """Generate a grounded response and return (answer_text, usage_dict)."""
    llm, prompt, completion_kwargs = prepare_completion(
        question,
        results,
        config,
        history=history,
        cancel_event=cancel_event,
        stream=False,
        conversation_only=conversation_only,
    )
    model_label = f"{config['model']}/{config['model_file']}"

    response = llm.create_completion(**completion_kwargs)

    if cancel_event is not None and cancel_event.is_set():
        raise GenerationStoppedError("Generation stopped by user.")

    try:
        choice = response["choices"][0]
        answer = choice["text"].strip()
        finish_reason = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError) as error:
        raise RuntimeError(
            f"Quantized model '{model_label}' returned an unexpected response."
        ) from error

    if not answer:
        raise RuntimeError(f"Model '{model_label}' returned an empty answer.")

    if conversation_only:
        answer = trim_refusal_followup(answer)

    if finish_reason == "length" and not ends_with_complete_sentence(answer):
        extra = "".join(
            stream_sentence_completion(
                llm,
                prompt,
                choice["text"],
                config["temperature"],
                cancel_event=cancel_event,
            )
        )
        if extra:
            answer = f"{answer}{extra}".strip()
        if not ends_with_complete_sentence(answer):
            last_end = max(answer.rfind("."), answer.rfind("!"), answer.rfind("?"))
            if last_end > 0:
                answer = answer[: last_end + 1].strip()

    usage = build_usage(response.get("usage"), prompt, answer, llm=llm)
    return answer, usage


def generate_answer(
    question,
    results,
    config,
    history=None,
    cancel_event=None,
    conversation_only: bool = False,
):
    """Generate a grounded response using 4-bit quantized Phi-4 Mini (GGUF)."""
    answer, usage_info = generate_answer_with_usage(
        question,
        results,
        config,
        history=history,
        cancel_event=cancel_event,
        conversation_only=conversation_only,
    )
    return answer


def generate_answer_stream(
    question,
    results,
    config,
    history=None,
    cancel_event=None,
    usage_out: dict | None = None,
    conversation_only: bool = False,
):
    """Stream tokens incrementally using 4-bit quantized Phi-4 Mini (GGUF)."""
    llm, prompt, completion_kwargs = prepare_completion(
        question,
        results,
        config,
        history=history,
        cancel_event=cancel_event,
        stream=True,
        conversation_only=conversation_only,
    )
    model_label = f"{config['model']}/{config['model_file']}"

    emitted = False
    chunk_count = 0
    collected = []
    last_usage = None
    finish_reason = None
    refusal_buffer = ""
    buffered_mode = conversation_only
    for chunk in llm.create_completion(**completion_kwargs):
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationStoppedError("Generation stopped by user.")
        if isinstance(chunk, dict) and isinstance(chunk.get("usage"), dict):
            last_usage = chunk["usage"]
        choice = chunk["choices"][0]
        if choice.get("finish_reason") is not None:
            finish_reason = choice.get("finish_reason")
        token = choice.get("text", "")
        if not token:
            continue

        if buffered_mode:
            refusal_buffer += token
            stripped_buf = refusal_buffer.lstrip()
            if is_refusal_prefix(stripped_buf):
                buffered_mode = False
                refusal_buffer = ""
                emitted = True
                chunk_count = 1
                collected = [NO_PASSAGES_REPLY]
                yield NO_PASSAGES_REPLY
                finish_reason = "stop"
                break
            if len(stripped_buf) >= 24 or (
                len(stripped_buf) >= 6 and not "i could not find".startswith(stripped_buf.casefold())
            ):
                buffered_mode = False
                emitted = True
                chunk_count += 1
                collected.append(refusal_buffer)
                yield refusal_buffer
                refusal_buffer = ""
            continue

        emitted = True
        chunk_count += 1
        collected.append(token)
        yield token

    if buffered_mode and refusal_buffer:
        emitted = True
        chunk_count += 1
        final_chunk = trim_refusal_followup(refusal_buffer)
        collected.append(final_chunk)
        yield final_chunk

    if cancel_event is not None and cancel_event.is_set():
        raise GenerationStoppedError("Generation stopped by user.")

    if not emitted:
        raise RuntimeError(f"Model '{model_label}' returned an empty answer.")

    partial_raw = "".join(collected)
    if finish_reason == "length" and not ends_with_complete_sentence(partial_raw):
        for token in stream_sentence_completion(
            llm,
            prompt,
            partial_raw,
            config["temperature"],
            cancel_event=cancel_event,
        ):
            chunk_count += 1
            collected.append(token)
            yield token

    if usage_out is not None:
        answer_text = "".join(collected).strip()
        if last_usage is not None:
            computed = build_usage(last_usage, prompt, answer_text, llm=llm)
        else:
            prompt_toks = estimate_tokens(prompt, llm=llm)
            completion_toks = max(chunk_count, estimate_tokens(answer_text, llm=llm))
            computed = {
                "prompt_tokens": prompt_toks,
                "completion_tokens": completion_toks,
                "total_tokens": prompt_toks + completion_toks,
            }
        usage_out.update(computed)
