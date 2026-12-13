import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException

import api
from api import AskRequest, FeedbackRequest, StopRequest, app
from src.feedback import list_feedback, record_answer, save_feedback


class FeedbackStorageTests(unittest.TestCase):
    def test_record_and_update_feedback_persists_to_disk(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            storage = Path(tmp_dir) / "feedback_store.json"

            created = record_answer(
                storage,
                message_id="msg-1",
                question="What is BM25?",
                answer="BM25 is a lexical ranking function [1].",
                retrieval_mode="hybrid",
                sources=[{"citation": 1, "source": "doc.md", "passage": 1}],
            )
            self.assertIsNone(created["feedback"])

            liked = save_feedback(storage, message_id="msg-1", feedback="like")
            self.assertEqual(liked["feedback"], "like")

            disliked = save_feedback(storage, message_id="msg-1", feedback="dislike")
            self.assertEqual(disliked["feedback"], "dislike")

            cleared = save_feedback(storage, message_id="msg-1", feedback=None)
            self.assertIsNone(cleared["feedback"])

            summary = list_feedback(storage)
            self.assertEqual(summary["total"], 1)
            self.assertEqual(summary["unrated"], 1)

            raw_items = json.loads(storage.read_text(encoding="utf-8"))
            self.assertEqual(len(raw_items), 1)
            self.assertEqual(raw_items[0]["message_id"], "msg-1")

    def test_invalid_feedback_value_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            storage = Path(tmp_dir) / "feedback_store.json"
            with self.assertRaises(ValueError):
                save_feedback(storage, message_id="msg-1", feedback="neutral")


class FeedbackApiTests(unittest.TestCase):
    def test_ask_and_feedback_endpoints_store_like_and_dislike(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            storage = Path(tmp_dir) / "feedback_store.json"
            fake_config = {
                "knowledge_base_path": Path(tmp_dir),
                "chunk_size_words": 180,
                "top_k": 4,
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "retrieval_mode": "hybrid",
                "hybrid_alpha": 0.5,
                "bm25_k1": 1.5,
                "bm25_b": 0.75,
                "feedback_storage_path": storage,
            }
            fake_answer = {
                "message_id": "msg-api-1",
                "question": "How does hybrid search work?",
                "answer": "It combines BM25 and vector similarity [1].",
                "stopped": False,
                "retrieval_mode": "hybrid",
                "sources": [
                    {
                        "citation": 1,
                        "source": "paper.pdf",
                        "passage": 2,
                        "score": 0.91,
                        "bm25_score": 10.5,
                        "vector_score": 0.82,
                        "text": "Hybrid retrieval combines lexical and dense search.",
                    }
                ],
            }

            with patch("api.load_config", return_value=fake_config), patch(
                "api.answer_question", return_value=fake_answer
            ):
                ask_payload = api.ask(
                    AskRequest(question="How does hybrid search work?", history=[])
                )
                self.assertEqual(ask_payload["message_id"], "msg-api-1")

                like_payload = api.submit_feedback(
                    FeedbackRequest(message_id="msg-api-1", feedback="like")
                )
                self.assertEqual(like_payload["status"], "saved")
                self.assertEqual(like_payload["record"]["feedback"], "like")

                summary = api.get_feedback()
                self.assertEqual(summary["total"], 1)
                self.assertEqual(summary["likes"], 1)
                self.assertEqual(summary["dislikes"], 0)

                dislike_payload = api.submit_feedback(
                    FeedbackRequest(message_id="msg-api-1", feedback="dislike")
                )
                self.assertEqual(dislike_payload["record"]["feedback"], "dislike")

                summary_after = api.get_feedback()
                self.assertEqual(summary_after["likes"], 0)
                self.assertEqual(summary_after["dislikes"], 1)

    def test_stop_endpoint_and_validation(self):
        stop_payload = api.stop(StopRequest(request_id="unknown-req"))
        self.assertEqual(stop_payload["status"], "not_found")

        with self.assertRaises(Exception):
            FeedbackRequest(message_id="msg-1", feedback="invalid")

        with patch("api.load_config", side_effect=ValueError("bad config")):
            with self.assertRaises(HTTPException) as ctx:
                api.submit_feedback(FeedbackRequest(message_id="msg-1", feedback="like"))
            self.assertEqual(ctx.exception.status_code, 400)

    def test_health_routes_and_single_jsx_css_ui_exist(self):
        health_payload = api.health()
        self.assertEqual(health_payload["status"], "healthy")
        self.assertEqual(health_payload["app"], "AI-Pedia")

        route_paths = [route.path for route in app.routes]
        self.assertIn("/health", route_paths)
        self.assertIn("/client-config", route_paths)
        self.assertIn("/ask", route_paths)
        self.assertIn("/ask/stream", route_paths)
        self.assertIn("/stop", route_paths)
        self.assertIn("/feedback", route_paths)
        self.assertIn("/auth/signup", route_paths)
        self.assertIn("/auth/signin", route_paths)
        self.assertIn("/conversations", route_paths)
        self.assertIn("/sources/view", route_paths)
        self.assertIn("/qa-dataset", route_paths)
        self.assertLess(route_paths.index("/feedback"), len(route_paths) - 1)

        project_root = Path(__file__).resolve().parents[1]
        self.assertFalse((project_root / "static").exists())
        self.assertTrue((project_root / "ui" / "index.html").is_file())
        self.assertTrue((project_root / "ui" / "App.jsx").is_file())
        self.assertTrue((project_root / "ui" / "styles.css").is_file())

        # Verify 'research' does not appear in the UI files
        for name in ("index.html", "App.jsx", "styles.css"):
            content = (project_root / "ui" / name).read_text(encoding="utf-8")
            self.assertNotIn("research", content.lower())


if __name__ == "__main__":
    unittest.main()
