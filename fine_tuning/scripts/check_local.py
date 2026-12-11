"""Pre-flight check for running the model on THIS laptop (4 GB RTX 3050).

    python scripts/check_local.py --adapter adapters/ft_r16_e6_final_v1

Checks: GPU and free memory, bitsandbytes/peft/transformers, the adapter folder, and that the base model is in the cache.
It loads nothing big, so it finishes in seconds.
"""
import argparse
import json
import sys
from pathlib import Path

ok_all = True


def line(ok, text):
    global ok_all
    ok_all &= bool(ok)
    print(("[ ok ] " if ok else "[FAIL] ") + text)


def warn(text):
    print("[warn] " + text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", help="folder with adapter_config.json")
    ap.add_argument("--model", default="microsoft/Phi-4-mini-instruct")
    ap.add_argument("--revision", help="pinned base-model commit (default: the one stored in the adapter's train_summary.json)")
    a = ap.parse_args()

    try:
        import torch
        line(True, f"torch {torch.__version__}")
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            gb = lambda x: x / 1024 ** 3
            line(True, f"GPU: {torch.cuda.get_device_name(0)}  total {gb(total):.1f} GB, free now {gb(free):.1f} GB")
            if gb(free) >= 3.4:
                line(True, "free GPU memory is enough for Phi-4-mini 4-bit (needs about 3.2 GB with its cache)")
            elif gb(free) >= 2.9:
                warn("free GPU memory is TIGHT (need about 3.2 GB). It may still work; close Chrome/video apps and "
                     "turn off 'hardware acceleration' in VS Code/Chrome to free ~0.3 GB.")
            else:
                line(False, "free GPU memory is below 2.9 GB: close other apps that use the GPU and run again.")
        else:
            line(False, "CUDA GPU not available to PyTorch (install the CUDA build of torch: https://pytorch.org/get-started/locally/). "
                 "On CPU it will run but very slowly.")
    except ImportError:
        line(False, "torch is not installed")

    for pkg in ("transformers", "peft", "bitsandbytes", "accelerate", "huggingface_hub", "fastapi", "uvicorn"):
        try:
            m = __import__(pkg)
            line(True, f"{pkg} {getattr(m, '__version__', '')}")
        except Exception as e:
            line(False, f"{pkg}: {type(e).__name__}: {e}")

    try:
        __import__("sentence_transformers")
        line(True, "sentence-transformers present (small talk can use embeddings)")
    except ImportError:
        print("[info] sentence-transformers not installed: small talk uses the n-gram matcher (fine, see README_LOCAL.md)")

    rev = a.revision
    if a.adapter:
        p = Path(a.adapter)
        cfgf = p / "adapter_config.json"
        line(cfgf.exists(), f"adapter_config.json in {p}")
        line((p / "adapter_model.safetensors").exists(), "adapter_model.safetensors present (about 90 MB)")
        if cfgf.exists():
            c = json.loads(cfgf.read_text(encoding="utf-8"))
            print(f"       trained on: {c.get('base_model_name_or_path')}   r={c.get('r')}  alpha={c.get('lora_alpha')}")
        ts = p / "train_summary.json"
        if ts.exists():
            d = json.loads(ts.read_text(encoding="utf-8"))
            print(f"       run: {d.get('run_name')}  epochs={d.get('epochs_planned')}  base_revision={d.get('base_revision')}")
            rev = rev or d.get("base_revision")
    else:
        print("[info] pass --adapter <folder> to check the adapter")

    try:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(repo_id=a.model, revision=rev, local_files_only=True))
        line(True, f"base model in the cache at revision {rev or 'main'}: {path}")
        size = sum(f.stat().st_size for f in path.glob("*.safetensors"))
        line(size > 5 * 1024 ** 3, f"model weights present: {size / 1024 ** 3:.1f} GB of .safetensors (expected about 7.7 GB)")
    except Exception as e:
        line(False, f"{a.model} (revision {rev or 'main'}) is not in the local cache: run python scripts/download_for_local.py  [{type(e).__name__}]")

    print("\nALL GOOD" if ok_all else "\nFix the [FAIL] lines above, then run again.")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())