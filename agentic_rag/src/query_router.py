from functools import lru_cache
import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request

import numpy as np

DEFAULT_SMALLTALK_PATH = Path(__file__).resolve().parent.parent / "smalltalk_responses.json"

IRRELEVANT_QUERY_MESSAGE = (
    "Please ask a relevant question about AI concepts, models, or the documents in the "
    "knowledge base. Off-topic or meaningless queries skip document retrieval to save time."
)

AI_DOMAIN_TERMS = {
    "ai", "ml", "dl", "nlp", "llm", "llms", "rag", "bm25", "bert", "roberta",
    "gpt", "phi", "transformer", "transformers", "attention", "self-attention",
    "embedding", "embeddings", "vector", "vectors", "neural", "network",
    "networks", "model", "models", "training", "inference", "token", "tokens",
    "retrieval", "retrieve", "chunk", "chunks", "chunking", "overlap", "rerank",
    "reranker", "reranking", "cross-encoder", "passage", "passages", "paper",
    "papers", "document", "documents", "learning", "deep", "machine", "gradient",
    "loss", "classification", "generation", "prompt", "prompts", "agent",
    "agents", "agentic", "workflow", "reasoning", "fine-tuning", "finetuning",
    "lora", "qlora", "quantized", "quantization", "architecture", "algorithm",
    "algorithms", "context", "concept", "concepts", "hybrid", "cosine",
    "semantic", "lexical", "encoder", "decoder", "hallucination", "hallucinations",
    "evaluation", "benchmark", "benchmarks", "metric", "metrics", "bleu", "rouge",
    "perplexity", "backpropagation", "activation", "softmax", "dropout",
    "overfitting", "underfitting", "dataset", "datasets", "corpus", "knowledge",
    "pedia", "aipedia", "gpu", "cuda", "gguf", "llama", "huggingface", "pytorch",
    "fastapi", "sqlite", "python", "summarize", "summary", "dense", "sparse",
}

FOLLOWUP_PATTERNS = re.compile(
    r"^(why|how|elaborate|explain more|tell me more|more details|details|"
    r"give an example|example|summarize|summarize that|what about that|"
    r"can you explain|clarify|what was my previous question)\b",
    re.IGNORECASE,
)

OFF_TOPIC_PATTERNS = re.compile(
    r"\b("
    r"weather|temperature outside|forecast|rain today|umbrella|"
    r"cricket|football|soccer|tennis|badminton|ipl|fifa|world cup|olympics|match score|"
    r"actor|actress|actors|actresses|celebrity|celebrities|bollywood|hollywood|tollywood|kollywood|"
    r"most famous|richest person|billionaire|movie|movies|film|cinema|director|oscar|grammy|"
    r"president|prime minister|politician|election|king|queen|capital of|country|countries|currency|"
    r"song|songs|lyrics|sing me|singer|musician|album|concert|tell me a joke|joke|meme|riddle|"
    r"recipe|cook|biryani|pizza|pasta|breakfast|dinner|lunch|restaurant|"
    r"horoscope|astrology|zodiac|girlfriend|boyfriend|dating|love advice|marriage|"
    r"stock price|bitcoin price|crypto price|lottery|gossip|who won|tallest|largest|longest|highest|"
    r"building|tower|burj|mountain|river|ocean|telephone|who invented|when was .* born|"
    r"photosynthesis|solar system|planet mars|mona lisa"
    r")\b",
    re.IGNORECASE,
)

NOISE_WORDS = {
    "test", "testing", "asdf", "qwerty", "zxcv", "blah", "bla", "foo", "bar",
    "idk", "nothing", "none", "nope", "whatever", "random", "useless", "xyz",
    "abc", "aaa", "lol", "lmao", "haha", "hmm", "hm", "yo", "bruh",
}


AI_DOMAIN_PROTOTYPES = (
    "Artificial intelligence, machine learning, deep learning, neural networks, and model training",
    "Large language models, transformers, self-attention, embeddings, tokens, and prompt engineering",
    "Retrieval-augmented generation, BM25, vector search, reranking, chunking, and document QA",
    "Natural language processing, POS tagging, translation, BLEU evaluation, and variational autoencoders",
    "Software-defined network intrusion detection, two-dimensional flake detection, and AI research papers",
)

OFF_TOPIC_PROTOTYPES = (
    "Actors, actresses, celebrities, movies, film directors, songs, music, and entertainment gossip",
    "Sports, cricket, football, tennis, swimming, Olympics, match scores, players, and tournaments",
    "Countries, capitals, presidents, politicians, geography, buildings, oceans, and world history",
    "Cooking recipes, food, baking, restaurants, weather forecast, horoscopes, and dating advice",
    "Dinosaurs, animals, plants, medicine, cars, smartphones, stock prices, and general trivia",
)


@lru_cache(maxsize=2)
def load_router_prototype_vectors(embedding_model_name: str):
    """Encode AI and non-AI domain prototypes once using the neural SentenceTransformer."""
    from src.retriever import SklearnVectorModel, load_embedding_model

    model = load_embedding_model(embedding_model_name)
    if isinstance(model, SklearnVectorModel):
        return None
    ai_vecs = model.encode(
        list(AI_DOMAIN_PROTOTYPES),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    off_vecs = model.encode(
        list(OFF_TOPIC_PROTOTYPES),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return model, np.asarray(ai_vecs, dtype=float), np.asarray(off_vecs, dtype=float)


def classify_query_semantically(
    question: str,
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> str | None:
    """Zero-shot semantic relevance check using dense embedding similarity (no fixed word list)."""
    try:
        loaded = load_router_prototype_vectors(embedding_model_name)
        if loaded is None:
            return None
        model, ai_vecs, off_vecs = loaded
        q_vec = model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        q_arr = np.asarray(q_vec, dtype=float).reshape(-1)
        ai_sim = float(np.max(ai_vecs @ q_arr))
        off_sim = float(np.max(off_vecs @ q_arr))
        if off_sim >= 0.25 and off_sim > ai_sim + 0.08:
            return "irrelevant"
        return "rag"
    except Exception:
        return None


def has_ai_relevance_signal(normalized: str) -> bool:
    """Check whether any query token clearly belongs to the AI/RAG technical domain."""
    tokens = set(normalized.split())
    return bool(tokens & AI_DOMAIN_TERMS)


def classify_query_with_gemini(
    question: str,
    model_name: str = "gemini-2.0-flash",
    timeout: float = 2.5,
) -> str | None:
    """Optionally classify query relevance using GEMINI_API_KEY / LLM_API_KEY."""
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
    if not api_key:
        return None

    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    prompt = (
        "You are a strict relevance router for an AI-Pedia knowledge assistant covering "
        "Artificial Intelligence, Machine Learning, Deep Learning, NLP, LLMs, RAG, and research papers. "
        "Decide if the user question is relevant to AI/ML/technical study or completely off-topic general knowledge "
        "(e.g., actors, movies, sports, politics, cooking, geography, weather, personal chat).\n"
        "Reply with ONLY one word: RELEVANT or IRRELEVANT.\n"
        f"Question: {question}"
    )
    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 8},
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        text = (
            body.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
            .strip()
            .upper()
        )
        if "IRRELEVANT" in text:
            return "irrelevant"
        if "RELEVANT" in text:
            return "rag"
    except (OSError, urllib.error.URLError, ValueError, KeyError, IndexError):
        return None
    return None


def normalize_query_key(text: str) -> str:
    """Lowercase and strip punctuation/extra spaces for smalltalk dictionary lookup."""
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").casefold())
    return " ".join(cleaned.split())


def load_smalltalk_responses(path: str | Path | None = None) -> dict[str, str]:
    target = Path(path) if path else DEFAULT_SMALLTALK_PATH
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        return {
            normalize_query_key(str(k)): str(v)
            for k, v in raw.items()
            if normalize_query_key(str(k)) and isinstance(v, str)
        }
    except (OSError, ValueError):
        return {}


def is_gibberish_or_noise(text: str, normalized: str) -> bool:
    if not normalized:
        return True
    alpha_chars = [ch for ch in normalized if ch.isalpha()]
    if len(alpha_chars) < 2:
        return True
    if re.search(r"(.)\1{4,}", normalized):
        return True

    tokens = normalized.split()
    if all(tok in NOISE_WORDS or tok.isdigit() for tok in tokens):
        return True

    # Single-word non-AI query with keyboard smash or 5+ consecutive consonants
    if len(tokens) == 1:
        word = tokens[0]
        if word in AI_DOMAIN_TERMS:
            return False
        vowels = sum(1 for ch in word if ch in "aeiouy")
        if len(word) >= 4 and vowels == 0:
            return True
        if re.search(r"[bcdfghjklmnpqrstvwxz]{5,}", word):
            return True
        if len(word) <= 3 and word not in {"why", "who", "how", "what"}:
            return True

    # Multi-word gibberish: require most non-AI tokens to look like consonant smash
    # so legitimate technical terms/acronyms (e.g. 'asynchronous', 'rnnlms') pass.
    smash_count = sum(
        1
        for t in tokens
        if t not in AI_DOMAIN_TERMS and re.search(r"[bcdfghjklmnpqrstvwxz]{6,}", t)
    )
    if smash_count >= max(2, (len(tokens) + 1) // 2):
        return True

    return False


def route_query(
    question: str,
    smalltalk_path: str | Path | None = None,
    history: list[dict] | None = None,
    use_gemini: bool = False,
    gemini_model: str = "gemini-2.0-flash",
    embedding_model: str | None = None,
) -> tuple[str, str | None]:
    """Classify a query before retrieval: ('smalltalk', reply), ('irrelevant', msg), or ('rag', None)."""
    normalized = normalize_query_key(question)
    smalltalk_map = load_smalltalk_responses(smalltalk_path)

    if normalized in smalltalk_map:
        return "smalltalk", smalltalk_map[normalized]

    # Prefix match for compound greetings like "hi aipedia how are you"
    for prefix in ("hi ", "hello ", "hey "):
        if normalized.startswith(prefix):
            rest = normalized[len(prefix):].strip()
            if rest in smalltalk_map:
                return "smalltalk", smalltalk_map[rest]

    if is_gibberish_or_noise(question, normalized):
        return "irrelevant", IRRELEVANT_QUERY_MESSAGE

    if history and FOLLOWUP_PATTERNS.search(normalized):
        return "rag", None

    is_ai_domain = has_ai_relevance_signal(normalized)
    if OFF_TOPIC_PATTERNS.search(normalized) and not is_ai_domain:
        return "irrelevant", IRRELEVANT_QUERY_MESSAGE

    if not is_ai_domain and use_gemini:
        gemini_verdict = classify_query_with_gemini(question, model_name=gemini_model)
        if gemini_verdict == "irrelevant":
            return "irrelevant", IRRELEVANT_QUERY_MESSAGE
        if gemini_verdict == "rag":
            return "rag", None

    if not is_ai_domain and embedding_model:
        semantic_verdict = classify_query_semantically(question, embedding_model_name=embedding_model)
        if semantic_verdict == "irrelevant":
            return "irrelevant", IRRELEVANT_QUERY_MESSAGE

    return "rag", None
