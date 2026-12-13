import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from src.generator import (
    GenerationStoppedError,
    build_messages,
    cancel_generation,
    format_phi4_prompt,
    generate_answer,
    load_gguf_model,
    register_request,
    unregister_request,
)


class GeneratorTests(unittest.TestCase):
    def test_messages_include_recent_history_sources_and_current_question(self):
        messages = build_messages(
            "How does attention work?",
            [SimpleNamespace(
                source="paper.pdf",
                chunk_index=3,
                text="Attention weights combine query and key representations.",
            )],
            [
                {"role": "user", "content": "What is a transformer?"},
                {"role": "assistant", "content": "A neural network architecture."},
            ],
        )

        self.assertEqual(messages[1]["content"], "What is a transformer?")
        self.assertEqual(messages[2]["content"], "A neural network architecture.")
        self.assertIn("[1] Source: paper.pdf (passage 3)", messages[3]["content"])
        self.assertIn("How does attention work?", messages[3]["content"])

    def test_history_is_limited_to_ten_turns(self):
        history = [
            {"role": "user", "content": f"Question {index}"}
            for index in range(25)
        ]
        messages = build_messages("Current question", [], history)

        self.assertEqual(len(messages), 22)
        self.assertEqual(messages[1]["content"], "Question 5")

    def test_format_phi4_prompt_contains_role_markers(self):
        prompt = format_phi4_prompt([
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Hi"},
        ])
        self.assertIn("<|system|>\nSys<|end|>", prompt)
        self.assertIn("<|user|>\nHi<|end|>", prompt)
        self.assertTrue(prompt.endswith("<|assistant|>\n"))

    def test_generate_answer_uses_gguf_completion(self):
        fake_llm = MagicMock()
        fake_llm.create_completion.return_value = {
            "choices": [{"text": "Attention links tokens [1]."}]
        }
        config = {
            "model": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
            "model_file": "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
            "model_revision": "main",
            "context_length": 4096,
            "n_gpu_layers": 0,
            "temperature": 0.2,
            "max_tokens": 800,
        }

        with patch("src.generator.load_gguf_model", return_value=fake_llm):
            answer = generate_answer(
                "How does attention work?",
                [SimpleNamespace(source="paper.pdf", chunk_index=1, text="Attention text.")],
                config,
            )

        self.assertEqual(answer, "Attention links tokens [1].")
        fake_llm.create_completion.assert_called_once()
        call_kwargs = fake_llm.create_completion.call_args.kwargs
        self.assertEqual(call_kwargs["max_tokens"], 800)
        self.assertEqual(call_kwargs["temperature"], 0.2)

    def test_cancel_generation_raises_generation_stopped_error(self):
        event = register_request("req-stop-1")
        try:
            self.assertTrue(cancel_generation("req-stop-1"))
            with self.assertRaises(GenerationStoppedError):
                generate_answer(
                    "Question?",
                    [],
                    {
                        "model": "m",
                        "model_file": "f",
                        "temperature": 0.2,
                        "max_tokens": 100,
                    },
                    cancel_event=event,
                )
        finally:
            unregister_request("req-stop-1")

    def test_load_gguf_model_downloads_and_initializes_llama(self):
        load_gguf_model.cache_clear()
        fake_llama_cls = MagicMock(return_value="fake-llama-instance")
        fake_llama_mod = ModuleType("llama_cpp")
        fake_llama_mod.Llama = fake_llama_cls

        fake_hf_mod = ModuleType("huggingface_hub")
        fake_hf_mod.hf_hub_download = MagicMock(return_value="/tmp/model.gguf")

        with patch.dict(
            sys.modules,
            {"llama_cpp": fake_llama_mod, "huggingface_hub": fake_hf_mod},
        ):
            llm = load_gguf_model(
                "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
                "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
                "main",
                4096,
                0,
            )

        self.assertEqual(llm, "fake-llama-instance")
        fake_hf_mod.hf_hub_download.assert_called_once_with(
            repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
            filename="microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
            revision="main",
        )
        fake_llama_cls.assert_called_once()
        load_gguf_model.cache_clear()

    def test_truncated_answer_completes_sentence(self):
        fake_llm = MagicMock()
        fake_llm.create_completion.side_effect = [
            {"choices": [{"text": "RAG combines retrieval and generation. In", "finish_reason": "length"}]},
            iter([
                {"choices": [{"text": " practice, it grounds answers."}]},
            ]),
        ]
        config = {
            "model": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
            "model_file": "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
            "model_revision": "main",
            "context_length": 4096,
            "n_gpu_layers": 0,
            "temperature": 0.01,
            "max_tokens": 512,
        }
        with patch("src.generator.load_gguf_model", return_value=fake_llm):
            answer = generate_answer(
                "What is RAG?",
                [SimpleNamespace(source="rag.pdf", chunk_index=1, text="RAG text.")],
                config,
            )
        self.assertEqual(answer, "RAG combines retrieval and generation. In practice, it grounds answers.")

    def test_conversation_only_drops_general_knowledge_after_refusal(self):
        from src.generator import generate_answer_stream

        fake_llm = MagicMock()
        fake_llm.create_completion.side_effect = [
            {
                "choices": [
                    {
                        "text": (
                            "I could not find relevant passages in the AI knowledge base. "
                            "However, India is home to wolves."
                        )
                    }
                ]
            },
            iter([
                {"choices": [{"text": "I could not find "}]},
                {"choices": [{"text": "relevant passages in the AI knowledge base. "}]},
                {"choices": [{"text": "However, India is home to wolves."}]},
            ]),
        ]
        config = {
            "model": "m",
            "model_file": "f",
            "model_revision": "main",
            "context_length": 4096,
            "n_gpu_layers": 0,
            "temperature": 0.01,
            "max_tokens": 512,
        }
        with patch("src.generator.load_gguf_model", return_value=fake_llm):
            ans = generate_answer(
                "can we see wolves in india",
                [],
                config,
                history=[{"role": "user", "content": "What is RAG?"}],
                conversation_only=True,
            )
            streamed = "".join(
                generate_answer_stream(
                    "can we see wolves in india",
                    [],
                    config,
                    history=[{"role": "user", "content": "What is RAG?"}],
                    conversation_only=True,
                )
            )
        self.assertEqual(ans, "I could not find relevant passages in the AI knowledge base.")
        self.assertEqual(streamed, "I could not find relevant passages in the AI knowledge base.")


if __name__ == "__main__":
    unittest.main()
