import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.retriever import (
    Passage,
    load_passages,
    retrieve,
    retrieve_bm25,
    retrieve_vector,
    retrieve_hybrid,
)


class RetrieverTests(unittest.TestCase):
    def test_cosine_similarity_ranks_the_closest_embedding_first(self):
        passages = (
            Passage("learning.pdf", "Neural networks adjust weights while learning.", 1),
            Passage("cooking.docx", "Pasta is cooked in boiling water.", 1),
        )

        class FakeModel:
            def encode(self, texts, **kwargs):
                return np.array([[1.0, 0.0]])

        with patch("src.retriever.load_embedding_model", return_value=FakeModel()), patch(
            "src.retriever.encode_passages",
            return_value=np.array([[0.98, 0.2], [0.0, 1.0]]),
        ):
            results = retrieve("How do neural networks learn?", passages, mode="vector")

        self.assertEqual(results[0].source, "learning.pdf")
        self.assertGreater(results[0].score, results[1].score)
        self.assertIsNotNone(results[0].vector_score)

    def test_bm25_ranks_lexical_matches_first(self):
        passages = (
            Passage("transformers.txt", "Attention mechanism is used in transformers.", 1),
            Passage("database.txt", "SQL queries retrieve rows from relational tables.", 1),
        )

        results = retrieve("transformers attention", passages, mode="bm25")

        self.assertEqual(results[0].source, "transformers.txt")
        self.assertGreater(results[0].score, results[1].score)
        self.assertIsNotNone(results[0].bm25_score)

    def test_hybrid_retrieval_combines_bm25_and_vector(self):
        passages = (
            Passage("match_both.txt", "Quantum computing uses qubits and superposition.", 1),
            Passage("match_vector_only.txt", "Advanced physics systems process probabilistic states.", 1),
            Passage("unrelated.txt", "Baking sourdough bread takes twenty four hours.", 1),
        )

        class FakeModel:
            def encode(self, texts, **kwargs):
                return np.array([[1.0, 0.0, 0.0]])

        # Fake embeddings: match_vector_only has high similarity, unrelated has 0
        fake_embeddings = np.array([
            [0.8, 0.2, 0.0],   # match_both
            [0.95, 0.1, 0.0],  # match_vector_only
            [0.0, 0.0, 1.0],   # unrelated
        ])

        with patch("src.retriever.load_embedding_model", return_value=FakeModel()), patch(
            "src.retriever.encode_passages",
            return_value=fake_embeddings,
        ):
            results = retrieve_hybrid("qubits and superposition in computing", passages, alpha=0.5)

        # match_both has strong BM25 match AND strong vector similarity
        self.assertEqual(results[0].source, "match_both.txt")
        self.assertIsNotNone(results[0].bm25_score)
        self.assertIsNotNone(results[0].vector_score)
        self.assertEqual(results[-1].source, "unrelated.txt")

    def test_hybrid_alpha_extremes(self):
        passages = (
            Passage("lexical.txt", "Apple banana cherry date.", 1),
            Passage("semantic.txt", "Citrus fruit and orchard produce.", 1),
        )

        class FakeModel:
            def encode(self, texts, **kwargs):
                return np.array([[1.0, 0.0]])

        # semantic.txt has high embedding similarity
        fake_embeddings = np.array([[0.1, 0.9], [0.9, 0.1]])

        with patch("src.retriever.load_embedding_model", return_value=FakeModel()), patch(
            "src.retriever.encode_passages",
            return_value=fake_embeddings,
        ):
            # alpha = 0.0 -> BM25 only: lexical.txt should be first
            bm25_first = retrieve("apple cherry", passages, mode="hybrid", alpha=0.0)
            self.assertEqual(bm25_first[0].source, "lexical.txt")

            # alpha = 1.0 -> Vector only: semantic.txt should be first
            vector_first = retrieve("apple cherry", passages, mode="hybrid", alpha=1.0)
            self.assertEqual(vector_first[0].source, "semantic.txt")

    def test_rrf_fusion_method(self):
        passages = (
            Passage("doc1.txt", "First document text", 1),
            Passage("doc2.txt", "Second document text", 1),
        )

        class FakeModel:
            def encode(self, texts, **kwargs):
                return np.array([[1.0]])

        with patch("src.retriever.load_embedding_model", return_value=FakeModel()), patch(
            "src.retriever.encode_passages",
            return_value=np.array([[1.0], [0.5]]),
        ):
            results = retrieve(
                "First", passages, mode="hybrid", fusion_method="rrf"
            )

        self.assertEqual(results[0].source, "doc1.txt")
        self.assertGreater(results[0].score, results[1].score)

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            retrieve("  ", [])

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            retrieve("valid query", [Passage("a", "b", 1)], mode="invalid_mode")

    def test_load_passages_reads_supported_text_files_recursively(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "nested"
            nested.mkdir()
            sample_text = ("Semantic retrieval compares sentence embeddings carefully. " * 40).strip()
            (nested / "notes.md").write_text(sample_text, encoding="utf-8")
            (root / "ignored.bin").write_bytes(b"not indexed")

            passages = load_passages(str(root), chunk_size=1000, chunk_overlap=200)

        self.assertGreaterEqual(len(passages), 3)
        self.assertEqual(passages[0].source, "nested/notes.md")
        self.assertTrue(all(len(p.text) <= 1000 for p in passages))
        tail_overlap = passages[0].text[-120:]
        self.assertIn(tail_overlap, passages[1].text)

    def test_reranker_reorders_candidates_with_highest_score_first(self):
        from types import SimpleNamespace

        passages = [
            Passage("low.txt", "How cross-encoder models work initially by keyword.", 1),
            Passage("high.txt", "Neural semantic scoring puts the best match first.", 1),
        ]
        fake_reranker = SimpleNamespace(
            predict=lambda pairs, show_progress_bar=False: [
                4.0 if "best match" in text else -2.0 for _, text in pairs
            ]
        )
        with patch("src.retriever.encode_passages", return_value=np.array([[1.0, 0.0], [0.8, 0.2]])), patch(
            "src.retriever.load_embedding_model",
            return_value=SimpleNamespace(encode=lambda *a, **kw: np.array([[1.0, 0.0]])),
        ), patch("src.retriever.load_reranker_model", return_value=fake_reranker):
            results = retrieve(
                "How do cross-encoder rerankers work?",
                passages,
                top_k=2,
                mode="hybrid",
                rerank_model="mock-reranker",
                use_reranker=True,
            )

        self.assertEqual(results[0].source, "high.txt")
        self.assertGreater(results[0].score, results[1].score)

    def test_reranker_filters_out_non_matching_zero_percent_passages(self):
        from types import SimpleNamespace

        passages = [
            Passage("irrelevant1.txt", "Random unrelated snippet one.", 1),
            Passage("irrelevant2.txt", "Random unrelated snippet two.", 1),
        ]
        fake_reranker = SimpleNamespace(
            predict=lambda pairs, show_progress_bar=False: [-10.0, -8.5]
        )
        with patch("src.retriever.encode_passages", return_value=np.array([[0.2, 0.8], [0.1, 0.9]])), patch(
            "src.retriever.load_embedding_model",
            return_value=SimpleNamespace(encode=lambda *a, **kw: np.array([[1.0, 0.0]])),
        ), patch("src.retriever.load_reranker_model", return_value=fake_reranker):
            results = retrieve(
                "Completely unrelated question",
                passages,
                top_k=5,
                mode="hybrid",
                rerank_model="mock-reranker",
                use_reranker=True,
                min_rerank_score=0.08,
            )

        self.assertEqual(results, [])

    def test_all_extracted_final_corpus_documents_are_read(self):
        project_root = Path(__file__).resolve().parents[1]
        corpus = project_root / "knowledge_base" / "final-corpus"
        expected_sources = {
            path.relative_to(corpus).as_posix()
            for path in corpus.rglob("*")
            if path.is_file() and path.suffix.casefold() in {
                ".txt", ".md", ".markdown", ".pdf", ".docx", ".pptx"
            }
        }

        passages = load_passages(str(corpus), chunk_size=1000, chunk_overlap=200)

        self.assertEqual({passage.source for passage in passages}, expected_sources)
        self.assertTrue(all(passage.text.strip() for passage in passages))
        pdf_pages = [p.page_number for p in passages if p.source.endswith(".pdf")]
        pptx_slides = [p.page_number for p in passages if p.source.endswith(".pptx")]
        self.assertTrue(pdf_pages and all(isinstance(n, int) and n >= 1 for n in pdf_pages))
        self.assertTrue(pptx_slides and all(isinstance(n, int) and n >= 1 for n in pptx_slides))


if __name__ == "__main__":
    unittest.main()
