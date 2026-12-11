"""Phase 3: QLoRA fine-tuning of the shared SLM on data/datasets/<version>_train.jsonl (+ _val.jsonl).

Everything comes from config.yaml (`training:`); the base model name + revision come from common/slm_config.yaml,
so training uses exactly the model every other system uses.

    python main.py --step train --dry-run     20 steps: checks that it fits the GPU, measures speed, saves nothing
    python main.py --step train               full run -> adapters/<run_name>/
    python main.py --step train --set training.epochs=2 --set training.run_name=ft_r16_e2_v1

What it does
  * 4-bit (NF4) base model + LoRA adapters (QLoRA), the loss is computed on the ANSWER tokens only
    (system prompt and question are masked), so the model learns to answer, not to repeat the prompt;
  * logs training loss AND validation loss, keeps the checkpoint with the lowest validation loss and stops early
    when validation loss stops improving (memorising);
  * saves ONLY the LoRA adapter + a copy of the configs + the logs + a loss curve in adapters/<run_name>/;
  * prints base-model vs fine-tuned answers for a few validation questions as a quick sanity check.
It uses transformers' Trainer + PEFT (the same method trl's SFTTrainer wraps; trl's arguments change between versions).
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .utils import get_logger, read_jsonl, resolve, set_seed

log = get_logger("train")


# ---------------------------------------------------------------------------------------------- data
def sha12(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def load_examples(path) -> list:
    rows = read_jsonl(path)
    if not rows:
        raise FileNotFoundError(f"{path} is missing or empty - run `python main.py --step build` first, "
                                f"or copy the v1_*.jsonl files into data/datasets/")
    for i, r in enumerate(rows):
        m = r.get("messages")
        if not m or m[-1]["role"] != "assistant" or m[-2]["role"] != "user":
            raise ValueError(f"{path} line {i + 1}: expected messages ending with user + assistant")
    return rows


def tokenize_example(tokenizer, messages: list, max_len: int):
    """Returns {input_ids, attention_mask, labels, truncated, masked_prompt} with labels = -100 on everything except
    the answer, or None if the prompt alone is longer than max_len."""
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if full.startswith(prompt):
        p_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    else:                                   # unusual template: train on all tokens (rare) - warned once by the caller
        p_len = 0
    truncated = len(ids) > max_len
    ids = ids[:max_len]
    if p_len >= len(ids):
        return None
    labels = [-100] * p_len + ids[p_len:]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels, "truncated": truncated,
            "masked_prompt": p_len > 0}


class ListDataset:
    """Minimal dataset (anything with __len__ and __getitem__ works for the Trainer)."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate_lists(batch: list, pad_id: int) -> dict:
    m = max(len(b["input_ids"]) for b in batch)
    return {"input_ids": [b["input_ids"] + [pad_id] * (m - len(b["input_ids"])) for b in batch],
            "attention_mask": [[1] * len(b["input_ids"]) + [0] * (m - len(b["input_ids"])) for b in batch],
            "labels": [b["labels"] + [-100] * (m - len(b["labels"])) for b in batch]}


def make_collator(pad_id: int):
    import torch

    def collate(batch):
        return {k: torch.tensor(v) for k, v in collate_lists(batch, pad_id).items()}
    return collate


def encode_rows(tokenizer, rows: list, max_len: int):
    out, truncated, skipped, unmasked = [], 0, 0, 0
    for r in rows:
        e = tokenize_example(tokenizer, r["messages"], max_len)
        if e is None:
            skipped += 1
            continue
        truncated += e.pop("truncated")
        unmasked += not e.pop("masked_prompt")
        out.append(e)
    return out, {"truncated": truncated, "skipped": skipped, "prompt_not_masked": unmasked}


# -------------------------------------------------------------------------------- version-robust helpers
def make_training_args(TA, tc: dict, out_dir, eval_steps: int, n_steps: int, dry_run: bool, has_val: bool = True):
    """Builds TrainingArguments and silently adapts to the installed transformers version: options that this
    version no longer has (e.g. warmup_ratio in transformers 5) are dropped with a warning; the warmup is given
    as an explicit number of steps, which every version understands."""
    params = set(inspect.signature(TA.__init__).parameters)
    kw = dict(output_dir=str(out_dir), per_device_train_batch_size=tc["batch_size"],
              per_device_eval_batch_size=tc["eval_batch_size"], gradient_accumulation_steps=tc["grad_accum"],
              num_train_epochs=tc["epochs"], learning_rate=float(tc["learning_rate"]),
              lr_scheduler_type=tc["lr_scheduler"], warmup_steps=max(1, int(round(tc["warmup_ratio"] * n_steps))),
              weight_decay=tc["weight_decay"], max_grad_norm=tc["max_grad_norm"], fp16=True,
              optim="paged_adamw_8bit" if tc["use_4bit"] else "adamw_torch", logging_steps=tc["logging_steps"],
              eval_steps=eval_steps, save_steps=eval_steps, seed=int(tc["seed"]), gradient_checkpointing=True,
              gradient_checkpointing_kwargs={"use_reentrant": False}, remove_unused_columns=False,
              label_names=["labels"], report_to="none", dataloader_num_workers=0, save_total_limit=2,
              save_strategy="steps", load_best_model_at_end=True, metric_for_best_model="eval_loss",
              greater_is_better=False)
    kw["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "steps" if has_val else "no"
    if not has_val or not tc.get("keep_best", True):      # no validation set (train on ALL pairs) or keep_best off: train every epoch, keep the final weights
        kw.update(save_strategy="no", load_best_model_at_end=False)
        kw.pop("metric_for_best_model", None)
        kw.pop("greater_is_better", None)
    if dry_run:
        kw.update(max_steps=n_steps, save_strategy="no", load_best_model_at_end=False)
    for k in [k for k in kw if k not in params]:
        log.warning("TrainingArguments has no option '%s' in this transformers version - skipped", k)
        kw.pop(k)
    return TA(**kw)


def dtype_kwarg() -> str:
    """transformers >= 4.56 calls it `dtype`; older versions `torch_dtype`."""
    try:
        import transformers
        from packaging.version import Version
        return "dtype" if Version(transformers.__version__.split("+")[0]) >= Version("4.56.0") else "torch_dtype"
    except Exception:
        return "torch_dtype"


def prepare_kbit(model, prepare_fn):
    """peft renamed/deprecated some arguments of prepare_model_for_kbit_training; try the variants in turn."""
    pp = set(inspect.signature(prepare_fn).parameters)
    extra = {}
    for name in ("activation_checkpointing_kwargs", "gradient_checkpointing_kwargs"):
        if name in pp:
            extra[name] = {"use_reentrant": False}
            break
    for kwargs in ({"use_gradient_checkpointing": True, **extra}, {"use_gradient_checkpointing": True}, {}):
        try:
            return prepare_fn(model, **kwargs)
        except TypeError:
            continue
    return prepare_fn(model)


# ---------------------------------------------------------------------------------------- analysis
def analyse_curves(log_history: list) -> dict:
    tr = [(h["step"], h["loss"]) for h in log_history if "loss" in h and "eval_loss" not in h]
    ev = [(h["step"], h["eval_loss"]) for h in log_history if "eval_loss" in h]
    info = {"best_eval_loss": None, "best_eval_step": None, "last_eval_loss": None, "last_train_loss": None,
            "overfitting_warning": False}
    if tr:
        info["last_train_loss"] = round(sum(x[1] for x in tr[-3:]) / len(tr[-3:]), 4)
    if ev:
        best = min(ev, key=lambda x: x[1])
        info.update(best_eval_loss=round(best[1], 4), best_eval_step=best[0], last_eval_loss=round(ev[-1][1], 4))
        if len(ev) >= 3 and tr:
            tr_at_best = [l for s, l in tr if s <= best[0]][-3:] or [tr[0][1]]
            train_then = sum(tr_at_best) / len(tr_at_best)
            info["overfitting_warning"] = bool(ev[-1][1] > best[1] * 1.03 and info["last_train_loss"] < train_then)
    return info


def save_curve(log_history: list, path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    tr = [(h["step"], h["loss"]) for h in log_history if "loss" in h and "eval_loss" not in h]
    ev = [(h["step"], h["eval_loss"]) for h in log_history if "eval_loss" in h]
    plt.figure(figsize=(7, 4))
    if tr:
        plt.plot(*zip(*tr), label="training loss")
    if ev:
        plt.plot(*zip(*ev), label="validation loss", marker="o")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


# --------------------------------------------------------------------------------------- generation
def sample_answers(model, tokenizer, val_rows: list, n: int = 5, max_new_tokens: int = 80) -> list:
    """Base model (adapter switched off) vs fine-tuned answers for a few validation questions."""
    import torch
    model.eval()
    model.config.use_cache = True
    out = []
    for r in val_rows[:n]:
        msgs = r["messages"][:-1]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)

        def gen():
            with torch.no_grad():
                ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
            new = ids[0][enc["input_ids"].shape[1]:]
            return tokenizer.decode(new, skip_special_tokens=True).strip(), int(len(new))

        ft, ft_n = gen()
        with model.disable_adapter():
            base, base_n = gen()
        out.append({"question": r["messages"][-2]["content"], "reference": r["messages"][-1]["content"],
                    "base_answer": base, "finetuned_answer": ft, "base_tokens": base_n, "finetuned_tokens": ft_n})
    return out


# ------------------------------------------------------------------------------------------ training
def train(cfg: dict, dry_run: bool = False) -> dict:
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback,
                              Trainer, TrainingArguments)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found. Run this on Kaggle/Colab with the accelerator set to GPU.")
    tc = cfg["training"]
    set_seed(int(tc["seed"]))
    slm = yaml.safe_load(resolve(cfg, cfg["paths"]["slm_config"]).read_text(encoding="utf-8"))
    base_name, base_rev = slm["model"]["name"], slm["model"].get("revision")
    ver = cfg["dataset"]["version"]
    ddir = resolve(cfg, cfg["paths"]["dataset_dir"])
    train_path, val_path = ddir / f"{ver}_train.jsonl", ddir / f"{ver}_val.jsonl"
    train_rows = load_examples(train_path)
    val_rows = load_examples(val_path) if (val_path.exists() and val_path.stat().st_size > 0) else []   # no val file = train on ALL pairs
    has_val = bool(val_rows)

    # the training prompts must contain the SAME system prompt every system uses at answer time
    sys_in_data = train_rows[0]["messages"][0]["content"].strip()
    if sys_in_data != slm["system_prompt"].strip():
        log.warning("SYSTEM PROMPT MISMATCH between the dataset and common/slm_config.yaml - rebuild the dataset "
                    "(python main.py --step build) before training, or the model learns a different prompt!")
    if dry_run:
        train_rows = train_rows[:tc["dry_run"]["train_examples"]]
        val_rows = val_rows[:tc["dry_run"]["val_examples"]]

    import peft
    import transformers
    log.info("versions: torch %s | transformers %s | peft %s", torch.__version__, transformers.__version__, peft.__version__)
    log.info("base model: %s @ %s | 4-bit: %s", base_name, (base_rev or "latest")[:12], tc["use_4bit"])
    tokenizer = AutoTokenizer.from_pretrained(base_name, revision=base_rev)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds_items, tstats = encode_rows(tokenizer, train_rows, tc["max_seq_len"])
    val_ds_items, vstats = encode_rows(tokenizer, val_rows, tc["max_seq_len"]) if has_val else ([], {})
    lens = [len(x["input_ids"]) for x in train_ds_items]
    log.info("train %d / val %d examples | tokens per example: mean %.0f, max %d | %s",
             len(train_ds_items), len(val_ds_items), sum(lens) / len(lens), max(lens), tstats)
    if tstats["prompt_not_masked"]:
        log.warning("for %d examples the chat template did not allow masking the prompt (trained on all tokens)",
                    tstats["prompt_not_masked"])

    kw = {"revision": base_rev, "device_map": {"": 0}, dtype_kwarg(): torch.float16}
    if tc["use_4bit"]:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16,
                                                       bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(base_name, **kw)
    model.config.use_cache = False
    model = prepare_kbit(model, prepare_model_for_kbit_training)
    lo = tc["lora"]
    model = get_peft_model(model, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"],
                                             target_modules=lo["target_modules"], bias="none", task_type="CAUSAL_LM"))
    for p in model.parameters():                                # fp16 training needs fp32 trainable weights
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    run_dir = resolve(cfg, tc["adapter_dir"]) / tc["run_name"]
    out_dir = Path(tempfile.mkdtemp()) if dry_run else run_dir / "checkpoints"
    bs, ga = tc["batch_size"], tc["grad_accum"]
    steps_per_epoch = math.ceil(len(train_ds_items) / (bs * ga))
    total_steps = steps_per_epoch * tc["epochs"]
    eval_steps = 10 if dry_run else tc["eval_steps"]
    n_steps = tc["dry_run"]["steps"] if dry_run else total_steps
    targs = make_training_args(TrainingArguments, tc, out_dir, eval_steps, n_steps, dry_run, has_val)
    callbacks = [] if (dry_run or not has_val or not tc.get("keep_best", True)) else \
        [EarlyStoppingCallback(early_stopping_patience=tc["early_stopping_patience"])]
    trainer = Trainer(model=model, args=targs, train_dataset=ListDataset(train_ds_items),
                      eval_dataset=ListDataset(val_ds_items) if has_val else None, data_collator=make_collator(tokenizer.pad_token_id),
                      callbacks=callbacks)

    log.info("%s: %d steps (%d per epoch x %d epochs), effective batch %d", "DRY RUN" if dry_run else "TRAINING",
             n_steps, steps_per_epoch, tc["epochs"], bs * ga)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    secs = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    metrics = trainer.evaluate() if has_val else {}
    info = analyse_curves(trainer.state.log_history)
    sec_per_step = secs / max(n_steps, 1)
    log.info("finished in %.1f min | peak GPU memory %.1f GB | %.1f s per step | final validation loss %s",
             secs / 60, peak, sec_per_step, "%.4f" % metrics["eval_loss"] if has_val else "n/a (no validation set)")

    samples = sample_answers(model, tokenizer, val_rows or train_rows, n=3 if dry_run else 5)
    for s in samples:
        print(f"\nQ: {s['question']}\n  reference : {s['reference']}\n  base      : {s['base_answer']}\n"
              f"  fine-tuned: {s['finetuned_answer']}   ({s['finetuned_tokens']} tokens)")

    if dry_run:
        full_steps = total_steps
        print(f"\nDRY RUN OK. Estimated full run: about {sec_per_step * full_steps / 60:.0f} minutes "
              f"for {full_steps} steps (estimate from {n_steps} steps - the real time can differ).")
        print("Check above: the fine-tuned answers must STOP by themselves (token count well below 80) and read sensibly.")
        return {"dry_run": True, "peak_gb": peak, "sec_per_step": sec_per_step}

    run_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(run_dir)                              # adapter only (small)
    summary = {"run_name": tc["run_name"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "base_model": base_name, "base_revision": base_rev, "precision": "4bit" if tc["use_4bit"] else "fp16",
               "dataset_version": ver, "train_file_sha": sha12(train_path), "val_file_sha": sha12(val_path) if has_val else None,
               "train_examples": len(train_ds_items), "val_examples": len(val_ds_items), **tstats,
               "keep_best": tc.get("keep_best", True),
               "kept_checkpoint": "best (lowest validation loss)" if (has_val and tc.get("keep_best", True)) else "final (all epochs)",
               "epochs_planned": tc["epochs"], "steps_planned": total_steps, "steps_done": trainer.state.global_step,
               "learning_rate": tc["learning_rate"], "lora": lo, "effective_batch": bs * ga,
               "train_minutes": round(secs / 60, 1), "peak_gpu_gb": round(peak, 1),
               "gpu": torch.cuda.get_device_name(0), "final_eval_loss": round(metrics["eval_loss"], 4) if has_val else None, "trained_on_all_pairs": not has_val, **info}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
    (run_dir / "samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
    cfg_copy = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "prompts"}
    (run_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg_copy, sort_keys=False, allow_unicode=True), encoding="utf-8")
    shutil.copy(resolve(cfg, cfg["paths"]["slm_config"]), run_dir / "slm_config_used.yaml")
    save_curve(trainer.state.log_history, run_dir / "loss_curve.png")
    shutil.rmtree(out_dir, ignore_errors=True)                  # checkpoints are not needed any more
    print(f"\nSaved adapter + logs to {run_dir}")
    if info["overfitting_warning"]:
        print("WARNING: validation loss rose while training loss kept falling (memorising). The best checkpoint "
              f"(step {info['best_eval_step']}) was kept; consider fewer epochs or a lower learning rate.")
    return summary
