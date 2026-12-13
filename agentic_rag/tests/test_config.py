import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from src.config import load_config


class ConfigTests(unittest.TestCase):
    def test_default_config_loads_hybrid_mode(self):
        config = load_config()
        self.assertEqual(config["retrieval_mode"], "hybrid")
        self.assertEqual(config["model"], "bartowski/microsoft_Phi-4-mini-instruct-GGUF")
        self.assertEqual(config["model_file"], "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf")
        self.assertEqual(config["context_length"], 4096)
        self.assertEqual(config["temperature"], 0.01)
        self.assertEqual(config["top_k"], 10)
        self.assertEqual(config["chunk_size"], 1000)
        self.assertEqual(config["chunk_overlap"], 200)
        self.assertEqual(config["rerank_model"], "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.assertTrue(config["use_reranker"])
        self.assertEqual(config["max_tokens"], 512)
        self.assertEqual(config["hybrid_alpha"], 0.5)
        self.assertEqual(config["bm25_k1"], 1.5)
        self.assertEqual(config["bm25_b"], 0.75)
        self.assertEqual(config["database_path"].name, "ai_pedia.db")
        self.assertEqual(config["cache_dir"].name, ".cache")
        self.assertEqual(config["qa_dataset_path"].name, "qa_pairs_filtered.json")

    def test_invalid_retrieval_mode_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_file = Path(tmp_dir) / "config.yaml"
            data = {
                "model": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
                "model_file": "Phi-4-mini-instruct-Q4_K_M.gguf",
                "temperature": 0.2,
                "max_tokens": 800,
                "knowledge_base_path": tmp_dir,
                "top_k": 4,
                "chunk_size_words": 180,
                "embedding_model": "test-model",
                "retrieval_mode": "unsupported",
            }
            config_file.write_text(yaml.safe_dump(data), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_config(config_file)

    def test_non_hybrid_mode_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_file = Path(tmp_dir) / "config.yaml"
            data = {
                "model": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
                "model_file": "Phi-4-mini-instruct-Q4_K_M.gguf",
                "temperature": 0.2,
                "max_tokens": 800,
                "knowledge_base_path": tmp_dir,
                "top_k": 4,
                "chunk_size_words": 180,
                "embedding_model": "test-model",
                "retrieval_mode": "vector",
            }
            config_file.write_text(yaml.safe_dump(data), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "must be 'hybrid'"):
                load_config(config_file)

    def test_invalid_alpha_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_file = Path(tmp_dir) / "config.yaml"
            data = {
                "model": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
                "model_file": "Phi-4-mini-instruct-Q4_K_M.gguf",
                "temperature": 0.01,
                "max_tokens": 800,
                "knowledge_base_path": tmp_dir,
                "top_k": 10,
                "chunk_size": 1000,
                "chunk_overlap": 200,
                "embedding_model": "test-model",
                "hybrid_alpha": 1.5,
            }
            config_file.write_text(yaml.safe_dump(data), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_config(config_file)

    def test_invalid_chunk_overlap_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_file = Path(tmp_dir) / "config.yaml"
            data = {
                "model": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
                "model_file": "Phi-4-mini-instruct-Q4_K_M.gguf",
                "temperature": 0.01,
                "max_tokens": 800,
                "knowledge_base_path": tmp_dir,
                "top_k": 10,
                "chunk_size": 1000,
                "chunk_overlap": 1000,
                "embedding_model": "test-model",
            }
            config_file.write_text(yaml.safe_dump(data), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_config(config_file)

    def test_feedback_storage_path_env_override(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            custom_path = Path(tmp_dir) / "custom_feedback.json"
            with patch.dict(os.environ, {"FEEDBACK_STORAGE_PATH": str(custom_path)}):
                config = load_config()
            self.assertEqual(config["feedback_storage_path"], custom_path.resolve())


if __name__ == "__main__":
    unittest.main()
