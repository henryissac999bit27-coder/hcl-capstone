"""Shared SLM client. Everyone calls the model ONLY through this file.

    from common.llm_client import SLMClient
    llm = SLMClient()                                        # base model, settings from slm_config.yaml
    llm = SLMClient(adapter_path="adapters/ft_r16_e3_v1")    # base + LoRA adapter
    out = llm.generate([{"role": "user", "content": "Hello"}])
    out -> {"text", "input_tokens", "output_tokens", "latency_s"}
"""
from __future__ import annotations

import time
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).with_name("slm_config.yaml")


class SLMClient:
    def __init__(self, config_path=None, adapter_path=None, model_name=None, precision=None):
        cfg = yaml.safe_load(Path(config_path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
        self.cfg = cfg
        self.model_name = model_name or cfg["model"]["name"]
        if not self.model_name or self.model_name == "TBD":
            raise ValueError("Model not chosen yet: set model.name in common/slm_config.yaml "
                             "(or pass model_name=... for the selection test).")
        self.precision = precision or cfg["model"].get("precision", "fp16")
        self.adapter_path = adapter_path or cfg["model"].get("adapter_path")
        self.gen_defaults = dict(cfg["generation"])
        self.default_system = cfg.get("system_prompt", "")
        self.enable_thinking = bool(cfg["generation"].get("enable_thinking", False))
        self._load()

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        m = self.cfg["model"]
        rev = m.get("revision")
        import os
        dm = m.get("device_map", "auto")
        if os.getenv("SLM_FORCE_GPU0") == "1":
            dm = {"": 0}        # whole model on GPU 0; 'auto' pushes layers to the CPU on a 4 GB card and 4-bit refuses that
        kwargs = {"device_map": dm, "revision": rev}
        if self.precision == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        else:
            kwargs["torch_dtype"] = torch.float16 if self.precision == "fp16" else torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, revision=rev)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        except (ValueError, KeyError) as e:
            if "Unrecognized configuration class" not in str(e):
                raise           # a real error (e.g. out of memory): show it, do not hide it behind the fallback
            # multimodal checkpoints (e.g. Gemma 4) may not map to AutoModelForCausalLM
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(self.model_name, **kwargs)
        if self.adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(self.adapter_path))
        self.model.eval()

    def _render(self, messages):
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=self.enable_thinking)
        except Exception:
            # some templates (e.g. Gemma) reject a system role: merge it into the first user turn
            msgs = [dict(x) for x in messages]
            if msgs and msgs[0]["role"] == "system":
                sys_txt = msgs.pop(0)["content"]
                if msgs and msgs[0]["role"] == "user":
                    msgs[0]["content"] = f"{sys_txt}\n\n{msgs[0]['content']}"
            return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=self.enable_thinking)

    def generate(self, messages, use_default_system=True, **overrides):
        """messages: [{"role": "system|user|assistant", "content": str}, ...]"""
        import torch
        from transformers import set_seed

        s = {**self.gen_defaults, **overrides}
        msgs = list(messages)
        if use_default_system and self.default_system and not any(x["role"] == "system" for x in msgs):
            msgs = [{"role": "system", "content": self.default_system}] + msgs

        text = self._render(msgs)
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        n_in = inputs["input_ids"].shape[1]

        gen_kwargs = {"max_new_tokens": int(s["max_new_tokens"]),
                      "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                      "repetition_penalty": float(s.get("repetition_penalty", 1.0))}
        temp = float(s.get("temperature", 0.0))
        if temp > 0:
            gen_kwargs.update(do_sample=True, temperature=temp, top_p=float(s.get("top_p", 1.0)))
        else:
            gen_kwargs.update(do_sample=False)

        set_seed(int(s.get("seed", 42)))
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        latency = time.perf_counter() - t0
        new_ids = out[0][n_in:]
        return {"text": self.tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
                "input_tokens": int(n_in), "output_tokens": int(len(new_ids)), "latency_s": float(latency)}
