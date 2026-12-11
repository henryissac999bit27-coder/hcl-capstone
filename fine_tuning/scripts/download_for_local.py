"""Download the base model (Phi-4-mini-instruct) to this machine's Hugging Face cache, at the SAME pinned revision
the adapter was trained on. After this, the server can run fully offline (HF_HUB_OFFLINE=1).

    python scripts/download_for_local.py                         # reads model + revision from ../common/slm_config.yaml
    python scripts/download_for_local.py --revision <commit>     # or give them yourself
    python scripts/download_for_local.py --model microsoft/Phi-4-mini-instruct

Only the weights the server needs are fetched (safetensors + tokenizer/config), about 7.7 GB in fp16.
The adapter is NOT on Hugging Face: copy adapters/<run_name>/ from Kaggle (see README_LOCAL.md).
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE.parents[1] / "common" / "slm_config.yaml"


def find_key(obj, wanted):
    """First value of a key whose name contains one of `wanted` (the slm_config.yaml layout is searched, not assumed)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(w in str(k).lower() for w in wanted) and isinstance(v, str) and v.strip():
                return v.strip()
        for v in obj.values():
            r = find_key(v, wanted)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, wanted)
            if r:
                return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--model")
    ap.add_argument("--revision")
    a = ap.parse_args()

    model, revision = a.model, a.revision
    cfg = Path(a.config)
    if cfg.exists() and not (model and revision):
        import yaml
        data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
        model = model or find_key(data, ["model_name", "model", "name"])
        revision = revision or find_key(data, ["revision"])
        print(f"read from {cfg}: model={model} revision={revision}")
    model = model or "microsoft/Phi-4-mini-instruct"
    if not revision or revision.lower() in ("main", "none", "null", "todo", "tbd"):
        print("WARNING: no pinned revision found. The newest model files will be downloaded; if the model was updated since "
              "training, the adapter may not match. Pass --revision <commit hash> (from slm_config.yaml / DECISIONS.md).")
        revision = None

    from huggingface_hub import snapshot_download
    path = snapshot_download(repo_id=model, revision=revision,
                             allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*", "*.py"],
                             ignore_patterns=["*.gguf", "onnx/*", "*.bin"])
    print(f"\nModel is in the cache: {path}\nNow the server can run offline: set HF_HUB_OFFLINE=1 (run_local.bat does it).")


if __name__ == "__main__":
    sys.exit(main())
