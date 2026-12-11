import unittest
from unittest.mock import patch
import numpy as np

from src.config import load_config
from src.pipeline import answer_question
from src.retriever import Passage


class PipelineTests(unittest.TestCase):
    @patch("src.pipeline.load_passages")
    @patch("src.retriever.load_embedding_model")
    @patch("src.retriever.encode_passages")
    def test_answer_question_retrieve_only(self, encode_mock, model_mock, load_mock):
        load_mock.return_value = [
            Passage("doc1.txt", "Attention is all you need for transformers.", 1),
            Passage("doc2.txt", "Gradient descent optimizes parameters.", 1),
        ]
        encode_mock.return_value = np.array([[0.9, 0.1], [0.1, 0.9]])

        class FakeModel:
            def encode(self, texts, **kwargs):
                return np.array([[1.0, 0.0]])

        model_mock.return_value = FakeModel()

        config = load_config()
        result = answer_question(
            "transformers attention",
            config,
            retrieve_only=True,
            mode="hybrid",
        )

        self.assertEqual(result["retrieval_mode"], "hybrid")
        self.assertEqual(result["answer"], "Retrieval-only mode; no language model was called.")
        self.assertTrue(len(result["sources"]) > 0)
        self.assertEqual(result["sources"][0]["source"], "doc1.txt")
        self.assertIn("bm25_score", result["sources"][0])
        self.assertIn("vector_score", result["sources"][0])

    def test_empty_question_raises(self):
        config = load_config()
        with self.assertRaises(ValueError):
            answer_question("   ", config)

    @patch("src.pipeline.load_passages")
    @patch("src.pipeline.retrieve", return_value=[])
    @patch("src.pipeline.generate_answer_with_usage", side_effect=AssertionError("LLM should not be called"))
    @patch("src.pipeline.generate_answer_stream", side_effect=AssertionError("LLM should not be called"))
    def test_no_matching_sources_returns_empty_sources_and_skips_llm(self, _stream_mock, _gen_mock, _ret_mock, load_mock):
        from src.pipeline import answer_question_stream

        load_mock.return_value = [Passage("doc1.txt", "Attention is all you need.", 1)]
        config = load_config()
        config["cache_dir"] = None

        res = answer_question("What is CheckList?", config)
        self.assertEqual(res["sources"], [])
        self.assertEqual(res["answer"], "I could not find relevant passages in the AI knowledge base.")

        events = list(answer_question_stream("What is CheckList?", config))
        self.assertEqual(events[0]["type"], "sources")
        self.assertEqual(events[0]["sources"], [])
        self.assertEqual(events[-1]["sources"], [])
        self.assertEqual(events[-1]["answer"], "I could not find relevant passages in the AI knowledge base.")

    def test_dominant_page_chosen_per_source(self):
        from types import SimpleNamespace
        from src.pipeline import summarize_sources_by_dominant_page

        results = [
            SimpleNamespace(source="rag.pdf", chunk_index=1, page_number=7, score=0.9054, bm25_score=5.0, vector_score=0.4, text="A" * 500),
            SimpleNamespace(source="rag.pdf", chunk_index=2, page_number=16, score=0.7269, bm25_score=6.0, vector_score=0.5, text="B" * 800),
            SimpleNamespace(source="other.pdf", chunk_index=1, page_number=1, score=0.5, bm25_score=3.0, vector_score=0.3, text="C" * 300),
            SimpleNamespace(source="rag.pdf", chunk_index=3, page_number=16, score=0.2481, bm25_score=4.0, vector_score=0.4, text="D" * 800),
        ]
        summarized = summarize_sources_by_dominant_page(results)
        self.assertEqual(len(summarized), 2)
        self.assertEqual(summarized[0]["source"], "rag.pdf")
        self.assertEqual(summarized[0]["page_number"], 16)
        self.assertEqual(summarized[1]["source"], "other.pdf")
        self.assertEqual(summarized[1]["page_number"], 1)

    @patch("src.pipeline.load_passages")
    @patch("src.pipeline.retrieve", return_value=[])
    @patch("src.pipeline.generate_answer_with_usage", return_value=("We discussed RAG and fine-tuning.", {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17}))
    def test_unmatched_query_with_history_uses_conversation_only_mode(self, gen_mock, _ret_mock, load_mock):
        load_mock.return_value = [Passage("doc1.txt", "Attention is all you need.", 1)]
        config = load_config()
        config["cache_dir"] = None
        history = [
            {"role": "user", "content": "What is RAG?"},
            {"role": "assistant", "content": "RAG stands for Retrieval-Augmented Generation."},
        ]
        res = answer_question("what are the topics we have discussed as of now", config, history=history)
        self.assertEqual(res["sources"], [])
        self.assertEqual(res["answer"], "We discussed RAG and fine-tuning.")
        self.assertTrue(gen_mock.call_args.kwargs["conversation_only"])


if __name__ == "__main__":
    unittest.main()
