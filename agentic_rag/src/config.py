import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_env_file(env_path):
    """Load key=value pairs from a local .env file without overwriting existing env vars."""
    path = Path(env_path)
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        clean_key = key.strip()
        clean_value = value.strip().strip('"').strip("'")
        if clean_key and clean_value:
            os.environ.setdefault(clean_key, clean_value)


def load_config(config_path=DEFAULT_CONFIG_PATH):
    """Load and validate settings, resolving the knowledge base from the app root."""
    config_path = Path(config_path).resolve()
    load_env_file(config_path.parent / ".env")
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")

    required = (
        "model",
        "model_file",
        "temperature",
        "max_tokens",
        "knowledge_base_path",
        "top_k",
        "embedding_model",
    )
    missing = [key for key in required if key not in config]
    if "chunk_size" not in config and "chunk_size_words" not in config:
        missing.append("chunk_size")
    if missing:
        raise ValueError(
            "Missing required configuration values: " + ", ".join(missing)
        )

    if "chunk_size" not in config:
        config["chunk_size"] = int(config["chunk_size_words"])

    config["chunk_size"] = int(config["chunk_size"])
    if config["top_k"] < 1 or config["chunk_size"] < 1:
        raise ValueError("top_k and chunk_size must be positive integers.")

    config.setdefault("chunk_overlap", round(config["chunk_size"] * 0.2))
    config["chunk_overlap"] = int(config["chunk_overlap"])
    if config["chunk_overlap"] < 0 or config["chunk_overlap"] >= config["chunk_size"]:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    config.setdefault("model_revision", "main")
    config.setdefault("context_length", 4096)
    config.setdefault("n_gpu_layers", 0)
    config.setdefault("rerank_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    config.setdefault("use_reranker", True)
    config.setdefault("min_rerank_score", 0.32)
    try:
        min_rerank = float(config["min_rerank_score"])
    except (TypeError, ValueError) as error:
        raise ValueError("min_rerank_score must be a number between 0.0 and 1.0.") from error
    if not (0.0 <= min_rerank <= 1.0):
        raise ValueError("min_rerank_score must be between 0.0 and 1.0.")
    config["min_rerank_score"] = min_rerank
    config.setdefault("use_gemini_router", True)
    config.setdefault("gemini_router_model", "gemini-2.0-flash")
    if int(config["context_length"]) < 512:
        raise ValueError("context_length must be at least 512.")

    # Hybrid retrieval settings with sensible defaults
    config.setdefault("retrieval_mode", "hybrid")
    config.setdefault("hybrid_alpha", 0.5)
    config.setdefault("bm25_k1", 1.5)
    config.setdefault("bm25_b", 0.75)

    mode = str(config["retrieval_mode"]).lower().strip()
    if mode != "hybrid":
        raise ValueError("retrieval_mode must be 'hybrid' for this application.")
    config["retrieval_mode"] = mode

    try:
        alpha = float(config["hybrid_alpha"])
    except (TypeError, ValueError) as error:
        raise ValueError("hybrid_alpha must be a number between 0.0 and 1.0.") from error

    if not (0.0 <= alpha <= 1.0):
        raise ValueError("hybrid_alpha must be between 0.0 and 1.0.")
    config["hybrid_alpha"] = alpha

    knowledge_base = Path(config["knowledge_base_path"])
    if not knowledge_base.is_absolute():
        knowledge_base = config_path.parent / knowledge_base
    config["knowledge_base_path"] = knowledge_base.resolve()

    config.setdefault("feedback_storage_path", "feedback_store.json")
    env_feedback_path = os.getenv("FEEDBACK_STORAGE_PATH")
    feedback_path = Path(env_feedback_path or config["feedback_storage_path"])
    if not feedback_path.is_absolute():
        feedback_path = config_path.parent / feedback_path
    config["feedback_storage_path"] = feedback_path.resolve()

    config.setdefault("database_path", "ai_pedia.db")
    env_db_path = os.getenv("AI_PEDIA_DB_PATH")
    db_path = Path(env_db_path or config["database_path"])
    if not db_path.is_absolute():
        db_path = config_path.parent / db_path
    config["database_path"] = db_path.resolve()

    config.setdefault("cache_dir", ".cache")
    cache_path = Path(config["cache_dir"])
    if not cache_path.is_absolute():
        cache_path = config_path.parent / cache_path
    config["cache_dir"] = cache_path.resolve()

    config.setdefault("qa_dataset_path", "qa_pairs_filtered.json")
    qa_path = Path(config["qa_dataset_path"])
    if not qa_path.is_absolute():
        qa_path = config_path.parent / qa_path
    config["qa_dataset_path"] = qa_path.resolve()

    config.setdefault("smalltalk_path", "smalltalk_responses.json")
    smalltalk_path = Path(config["smalltalk_path"])
    if not smalltalk_path.is_absolute():
        smalltalk_path = config_path.parent / smalltalk_path
    config["smalltalk_path"] = smalltalk_path.resolve()

    env_api_base = os.getenv("AI_PEDIA_API_BASE_URL")
    raw_base = env_api_base if env_api_base is not None else config.get("api_base_url", "")
    config["api_base_url"] = str(raw_base or "").strip().rstrip("/")

    config["project_root"] = config_path.parent
    return config
