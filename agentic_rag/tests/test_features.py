import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from docx import Document

from src.database import (
    add_message,
    authenticate_user,
    create_conversation,
    create_session,
    create_user,
    delete_conversation,
    delete_session,
    get_conversation,
    get_conversation_history,
    get_user_by_session,
    list_conversations,
    update_message_feedback,
)
from src.doc_preview import prepare_source_preview, resolve_source_path
from src.pipeline import answer_question_stream
from src.qa_dataset import generate_qa_dataset
from src.retriever import load_passages


class DatabaseAuthAndMemoryTests(unittest.TestCase):
    def test_signup_signin_sessions_and_chat_memory(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.db"

            user = create_user(db_path, "Ada Lovelace", "ada@example.com", "secret123")
            self.assertEqual(user["name"], "Ada Lovelace")
            self.assertEqual(user["email"], "ada@example.com")

            with self.assertRaises(ValueError):
                create_user(db_path, "Duplicate", "ADA@example.com", "secret123")

            with self.assertRaises(ValueError):
                authenticate_user(db_path, "ada@example.com", "wrong-pass")

            signed_in = authenticate_user(db_path, "ada@example.com", "secret123")
            self.assertEqual(signed_in["id"], user["id"])

            token = create_session(db_path, user["id"])
            resolved = get_user_by_session(db_path, token)
            self.assertEqual(resolved["email"], "ada@example.com")

            conv = create_conversation(db_path, user["id"])
            add_message(
                db_path,
                user_id=user["id"],
                conversation_id=conv["id"],
                message_id="m1",
                question="What is attention?",
                answer="Attention maps queries and keys [1].",
                sources=[{"citation": 1, "source": "paper.pdf", "passage": 1}],
                retrieval_mode="hybrid",
                stopped=False,
            )
            add_message(
                db_path,
                user_id=user["id"],
                conversation_id=conv["id"],
                message_id="m2",
                question="Interrupted question?",
                answer="Generation stopped.",
                sources=[],
                retrieval_mode="hybrid",
                stopped=True,
            )

            history = get_conversation_history(db_path, user["id"], conv["id"])
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0]["content"], "What is attention?")
            self.assertEqual(history[1]["content"], "Attention maps queries and keys [1].")

            self.assertTrue(update_message_feedback(db_path, "m1", "like", user_id=user["id"]))
            loaded = get_conversation(db_path, user["id"], conv["id"])
            self.assertEqual(loaded["title"], "What is attention?")
            self.assertEqual(loaded["messages"][0]["feedback"], "like")

            convs = list_conversations(db_path, user["id"])
            self.assertEqual(len(convs), 1)
            self.assertEqual(convs[0]["message_count"], 2)

            # Verify strict user isolation
            other_user = create_user(db_path, "Bob", "bob@example.com", "secret456")
            self.assertEqual(list_conversations(db_path, other_user["id"]), [])
            self.assertIsNone(get_conversation(db_path, other_user["id"], conv["id"]))
            self.assertFalse(delete_conversation(db_path, other_user["id"], conv["id"]))

            self.assertTrue(delete_conversation(db_path, user["id"], conv["id"]))
            self.assertIsNone(get_conversation(db_path, user["id"], conv["id"]))

            delete_session(db_path, token)
            self.assertIsNone(get_user_by_session(db_path, token))


class SourcePreviewTests(unittest.TestCase):
    def test_docx_converted_to_pdf_only_when_viewed_and_traversal_blocked(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            kb_dir = Path(tmp_dir) / "kb"
            cache_dir = Path(tmp_dir) / "cache"
            kb_dir.mkdir()

            docx_path = kb_dir / "notes.docx"
            doc = Document()
            doc.add_heading("Transformer Architecture", level=1)
            doc.add_paragraph("Self-attention weighs token relationships across sequences.")
            table = doc.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "Layer"
            table.cell(0, 1).text = "Multi-Head Attention"
            doc.save(docx_path)

            md_path = kb_dir / "guide.md"
            md_path.write_text("# AI Guide\nRAG grounds LLM answers.", encoding="utf-8")

            # Retrieval reads raw .docx directly without calling doc_preview or writing preview PDFs
            passages = load_passages(str(kb_dir), chunk_size=250, chunk_overlap=50, cache_dir=str(cache_dir))
            self.assertTrue(any("notes.docx" in p.source for p in passages))
            self.assertFalse((cache_dir / "preview_pdfs").exists())
            self.assertTrue(any(cache_dir.glob("passages_*.json")))

            # Only when clicked for user viewing, .docx converts to a real cached PDF
            kind, out = prepare_source_preview(kb_dir, "notes.docx", cache_dir)
            self.assertEqual(kind, "pdf")
            pdf_file = Path(out)
            self.assertTrue(pdf_file.is_file())
            self.assertTrue(pdf_file.read_bytes().startswith(b"%PDF-"))

            kind_md, html_body = prepare_source_preview(kb_dir, "guide.md", cache_dir)
            self.assertEqual(kind_md, "html")
            self.assertIn("AI Guide", html_body)

            with self.assertRaises(ValueError):
                resolve_source_path(kb_dir, "../secret.txt")


class QADatasetTests(unittest.TestCase):
    def test_stratified_and_random_filtered_json_quotas(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            kb_dir = Path(tmp_dir) / "corpus"
            kb_dir.mkdir()
            (kb_dir / "transformers.md").write_text(
                "Self-attention allows each token in a transformer to attend directly to all other tokens in the sequence. "
                "Multi-head attention projects queries, keys, and values into multiple subspaces for richer representation learning. "
                "Positional encodings inject token order information into embeddings without recurrence or convolution.",
                encoding="utf-8",
            )
            (kb_dir / "rag.txt").write_text(
                "Retrieval-augmented generation combines non-parametric document retrieval with parametric neural generation models. "
                "Hybrid search blends sparse BM25 lexical matching with dense semantic vector similarity for higher recall. "
                "Grounding generated statements with inline citations reduces factual hallucination in knowledge systems.",
                encoding="utf-8",
            )

            out_json = Path(tmp_dir) / "qa_pairs_filtered.json"
            dataset = generate_qa_dataset(
                knowledge_base_path=kb_dir,
                output_path=out_json,
                total_count=20,
                chunk_size=300,
                chunk_overlap=60,
                seed=7,
            )

            self.assertTrue(out_json.is_file())
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            meta = parsed["metadata"]
            self.assertTrue(meta["filtered"])
            self.assertEqual(meta["total_pairs"], len(parsed["qa_pairs"]))
            self.assertEqual(meta["counts_by_style"]["factual"], 4)
            self.assertEqual(meta["counts_by_style"]["short_qa"], 4)
            self.assertEqual(meta["counts_by_style"]["smalltalk"], 4)
            self.assertEqual(meta["counts_by_style"]["usage"], 8)
            self.assertEqual(meta["percentages_by_style"]["factual"], 20.0)
            self.assertEqual(meta["percentages_by_style"]["short_qa"], 20.0)
            self.assertTrue(all(item["passed_filter"] for item in parsed["qa_pairs"]))


class StreamingPipelineTests(unittest.TestCase):
    def test_answer_question_stream_yields_sources_tokens_and_done(self):
        fake_llm = MagicMock()
        fake_llm.create_completion.return_value = iter([
            {"choices": [{"text": "Hybrid "}]},
            {"choices": [{"text": "search [1]."}]},
        ])
        with tempfile.TemporaryDirectory() as tmp_dir:
            kb_dir = Path(tmp_dir)
            (kb_dir / "ai.md").write_text("Hybrid search blends BM25 and dense vectors.", encoding="utf-8")
            config = {
                "model": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
                "model_file": "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
                "model_revision": "main",
                "context_length": 2048,
                "n_gpu_layers": 0,
                "temperature": 0.2,
                "max_tokens": 120,
                "knowledge_base_path": kb_dir,
                "top_k": 2,
                "chunk_size_words": 50,
                "embedding_model": "test-model",
                "retrieval_mode": "hybrid",
                "hybrid_alpha": 0.5,
                "bm25_k1": 1.5,
                "bm25_b": 0.75,
            }
            fake_results = [SimpleNamespace(source="ai.md", chunk_index=1, score=0.9, bm25_score=1.0, vector_score=0.8, text="Hybrid search blends BM25 and dense vectors.")]
            with patch("src.pipeline.retrieve", return_value=fake_results), patch(
                "src.generator.load_gguf_model", return_value=fake_llm
            ):
                events = list(answer_question_stream("What is hybrid search?", config, request_id="stream-1"))

            types = [evt["type"] for evt in events]
            self.assertEqual(types, ["sources", "token", "token", "done"])
            self.assertEqual(events[-1]["answer"], "Hybrid search [1].")
            self.assertFalse(events[-1]["stopped"])
            self.assertIn("usage", events[-1])
            self.assertGreater(events[-1]["usage"]["total_tokens"], 0)

    def test_concurrent_load_gguf_model_serializes_initialization(self):
        import sys
        import threading
        import time
        from src.generator import load_gguf_model

        load_gguf_model.cache_clear()
        init_calls = []

        def fake_llama(**kwargs):
            init_calls.append(kwargs["model_path"])
            time.sleep(0.05)
            return MagicMock()

        fake_llama_mod = SimpleNamespace(Llama=fake_llama)
        fake_hf_mod = SimpleNamespace(
            try_to_load_from_cache=lambda **kwargs: None,
            hf_hub_download=lambda **kwargs: "model.gguf",
        )
        results = []
        with patch.dict(sys.modules, {"llama_cpp": fake_llama_mod, "huggingface_hub": fake_hf_mod}):
            threads = [
                threading.Thread(
                    target=lambda: results.append(load_gguf_model("repo", "file.gguf", "main", 2048, 0))
                )
                for _ in range(3)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        load_gguf_model.cache_clear()
        self.assertEqual(len(init_calls), 1)
        self.assertEqual(len(results), 3)
        self.assertIs(results[0], results[1])
        self.assertIs(results[1], results[2])

    def test_ask_stream_endpoint_and_ui_sse_watchdog(self):
        import time
        import api
        from api import AskRequest

        app_jsx = (Path(__file__).resolve().parents[1] / "ui" / "App.jsx").read_text(encoding="utf-8")
        self.assertIn("split(/\\r?\\n\\r?\\n/)", app_jsx)
        self.assertIn("timedOut", app_jsx)

        def slow_events():
            yield {"type": "sources", "message_id": "m1", "retrieval_mode": "hybrid", "sources": []}
            time.sleep(0.08)
            yield {"type": "token", "text": "Hello"}
            yield {
                "type": "done",
                "message_id": "m1",
                "question": "Hi there",
                "answer": "Hello",
                "stopped": False,
                "retrieval_mode": "smalltalk",
                "sources": [],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        with tempfile.TemporaryDirectory() as tmp_dir:
            fake_config = {
                "feedback_storage_path": Path(tmp_dir) / "feedback.json",
                "database_path": Path(tmp_dir) / "ai_pedia.db",
            }
            fake_req = SimpleNamespace(headers={}, cookies={})
            req_model = AskRequest(question="Hi there", history=[], request_id="req-test-1")
            with patch.object(api, "answer_question_stream", return_value=slow_events()):
                chunks = list(api.stream_events_sse(req_model, fake_config, None, [], keepalive_seconds=0.03))
                response = api.ask_stream(req_model, fake_req)

        body = "".join(chunks)
        self.assertIn(": keepalive\n\n", body)
        self.assertIn('"type": "done"', body)
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.media_type)


class QueryRouterAndUiTests(unittest.TestCase):
    def test_smalltalk_and_irrelevant_queries_skip_retrieval(self):
        from src.config import load_config
        from src.pipeline import answer_question
        from src.query_router import IRRELEVANT_QUERY_MESSAGE, route_query

        config = load_config()
        with patch("src.pipeline.load_passages") as load_mock, patch(
            "src.pipeline.retrieve"
        ) as retrieve_mock:
            greet = answer_question("Hi!!", config)
            self.assertEqual(greet["retrieval_mode"], "smalltalk")
            self.assertEqual(greet["sources"], [])
            self.assertIn("AI concepts", greet["answer"])

            how = answer_question("How are you?", config)
            self.assertEqual(how["retrieval_mode"], "smalltalk")
            self.assertEqual(how["sources"], [])

            pref = answer_question("Can you keep the next explanation brief and easy to follow?", config)
            self.assertEqual(pref["retrieval_mode"], "smalltalk")
            self.assertEqual(pref["sources"], [])

            gibberish = answer_question("asdfghjkl", config)
            self.assertEqual(gibberish["retrieval_mode"], "irrelevant")
            self.assertEqual(gibberish["sources"], [])
            self.assertEqual(gibberish["answer"], IRRELEVANT_QUERY_MESSAGE)

            off_topic = answer_question("Tell me a joke about cricket", config)
            self.assertEqual(off_topic["retrieval_mode"], "irrelevant")
            self.assertEqual(off_topic["sources"], [])

            actor_query = answer_question("who is the most famous actor in this world", config)
            self.assertEqual(actor_query["retrieval_mode"], "irrelevant")
            self.assertEqual(actor_query["sources"], [])

            for general_q in ("who invented the telephone", "what is the tallest building in Dubai"):
                general_resp = answer_question(general_q, config)
                self.assertEqual(general_resp["retrieval_mode"], "irrelevant")
                self.assertEqual(general_resp["sources"], [])

            from src.generator import build_prompt_fitting_context

            big_passages = [
                SimpleNamespace(source=f"doc{i}.txt", chunk_index=1, text=("attention transformer " * 40))
                for i in range(10)
            ]
            tight_prompt = build_prompt_fitting_context("What is attention?", big_passages, [], 512, 140)
            self.assertLess(tight_prompt.count("Source: doc"), 10)

            with patch("src.query_router.classify_query_with_gemini", return_value="irrelevant"):
                subtle_off_topic = answer_question("Can you tell me about photosynthesis?", config)
                self.assertEqual(subtle_off_topic["retrieval_mode"], "irrelevant")
                self.assertEqual(subtle_off_topic["sources"], [])

            with patch("src.query_router.classify_query_with_gemini", return_value=None), patch(
                "src.query_router.classify_query_semantically", return_value="irrelevant"
            ):
                unseen_off_topic = answer_question("How do dinosaurs go extinct?", config)
                self.assertEqual(unseen_off_topic["retrieval_mode"], "irrelevant")
                self.assertEqual(unseen_off_topic["sources"], [])

            load_mock.assert_not_called()
            retrieve_mock.assert_not_called()

        kind_followup, _ = route_query(
            "Explain more",
            smalltalk_path=config["smalltalk_path"],
            history=[{"role": "user", "content": "What is self-attention?"}],
        )
        self.assertEqual(kind_followup, "rag")

    def test_ui_shows_online_single_vertical_sources_and_no_new_chat_in_topbar(self):
        import re

        root = Path(__file__).resolve().parents[1]
        app_jsx = (root / "ui" / "App.jsx").read_text(encoding="utf-8")
        gen_py = (root / "src" / "generator.py").read_text(encoding="utf-8")

        self.assertIn("Online", app_jsx)
        self.assertNotIn("Hybrid AI mode", app_jsx)
        self.assertNotIn("New chat", app_jsx)
        self.assertNotIn("source-cards-grid", app_jsx)
        self.assertNotIn("research", app_jsx.lower())
        self.assertNotIn("localStorage.getItem", app_jsx)
        self.assertNotIn("/auth/me", app_jsx)
        self.assertNotIn("Passage {source.passage}", app_jsx)
        self.assertNotIn("Match ${", app_jsx)
        self.assertIn("Page ${source.page_number}", app_jsx)
        self.assertIn('replace(/\\s*\\[\\d+\\]/g, "")', app_jsx)
        self.assertIn("without inline citation numbers", gen_py)

        # Verify every literal CSS class name in App.jsx has no '-' hyphen
        for cls in re.findall(r'className="([^"]+)"', app_jsx):
            self.assertNotIn("-", cls)

        # Verify UI works 100% offline with local React/Babel vendor bundles and zero external URLs
        index_html = (root / "ui" / "index.html").read_text(encoding="utf-8")
        styles_css = (root / "ui" / "styles.css").read_text(encoding="utf-8")
        self.assertNotRegex(index_html, r"https?://")
        self.assertNotRegex(styles_css, r"https?://")
        for vendor_name in (
            "react.production.min.js",
            "react-dom.production.min.js",
            "babel.min.js",
        ):
            self.assertTrue((root / "ui" / "vendor" / vendor_name).is_file())
            self.assertIn(f"/vendor/{vendor_name}", index_html)

    def test_answer_cache_returns_instant_cached_response(self):
        from src.pipeline import answer_question

        with tempfile.TemporaryDirectory() as tmp_dir:
            kb_dir = Path(tmp_dir) / "kb"
            cache_dir = Path(tmp_dir) / "cache"
            kb_dir.mkdir()
            (kb_dir / "doc.md").write_text("Transformers rely on self-attention.", encoding="utf-8")
            config = {
                "model": "m",
                "model_file": "f",
                "temperature": 0.2,
                "max_tokens": 140,
                "knowledge_base_path": kb_dir,
                "cache_dir": cache_dir,
                "top_k": 2,
                "chunk_size_words": 50,
                "embedding_model": "test-model",
                "retrieval_mode": "hybrid",
                "hybrid_alpha": 0.5,
            }
            fake_llm = MagicMock()
            fake_llm.create_completion.return_value = {
                "choices": [{"text": "Transformers rely on self-attention."}]
            }
            fake_res = [SimpleNamespace(source="doc.md", chunk_index=1, score=0.9, bm25_score=1.0, vector_score=0.8, text="Transformers rely on self-attention.")]
            with patch("src.pipeline.retrieve", return_value=fake_res), patch(
                "src.generator.load_gguf_model", return_value=fake_llm
            ):
                first = answer_question("What do transformers rely on?", config)
                self.assertEqual(first["answer"], "Transformers rely on self-attention.")

            # Second call serves from cache without calling retrieve or LLM
            with patch("src.pipeline.retrieve", side_effect=AssertionError("Should use cache")), patch(
                "src.generator.load_gguf_model", side_effect=AssertionError("Should use cache")
            ):
                second = answer_question("What do transformers rely on?", config)
                self.assertEqual(second["answer"], "Transformers rely on self-attention.")
                self.assertEqual(len(second["sources"]), 1)

    def test_cloudflared_url_extraction(self):
        from main import extract_trycloudflare_url

        sample_log = "2026-12-04 INF |  https://alpha-beta-ai-123.trycloudflare.com  |"
        self.assertEqual(
            extract_trycloudflare_url(sample_log),
            "https://alpha-beta-ai-123.trycloudflare.com",
        )
        self.assertIsNone(
            extract_trycloudflare_url(
                'failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel": reset'
            )
        )
        self.assertIsNone(extract_trycloudflare_url("no link here"))

    def test_no_single_underscore_prefixed_methods(self):
        import ast

        root = Path(__file__).resolve().parents[1]
        py_files = [root / "api.py", root / "main.py", root / "generate_qa.py", *sorted((root / "src").glob("*.py"))]
        for file_path in py_files:
            tree = ast.parse(file_path.read_text(encoding="utf-8"))
            bad = []
            for node in ast.walk(tree):
                names = []
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.append(node.name)
                elif isinstance(node, ast.arg):
                    names.append(node.arg)
                elif isinstance(node, ast.Name):
                    names.append(node.id)
                elif isinstance(node, ast.Attribute):
                    names.append(node.attr)
                for name in names:
                    if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
                        bad.append((node.lineno, name))
            self.assertEqual(bad, [], f"Underscore-prefixed identifiers found in {file_path}: {bad}")

    def test_usage_and_proxy_base_url_configuration(self):
        import os
        import api
        from src.config import load_config
        from src.pipeline import answer_question

        with patch.dict(os.environ, {"AI_PEDIA_API_BASE_URL": "https://proxy.example.com/siva/"}):
            cfg = load_config()
            self.assertEqual(cfg["api_base_url"], "https://proxy.example.com/siva")
            client_cfg = api.client_config()
            self.assertEqual(client_cfg["api_base_url"], "https://proxy.example.com/siva")

        fake_llm = MagicMock()
        fake_llm.create_completion.return_value = {
            "choices": [{"text": "RAG grounds answers."}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 5, "total_tokens": 47},
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            kb_dir = Path(tmp_dir)
            (kb_dir / "doc.md").write_text("RAG grounds answers.", encoding="utf-8")
            config = {
                "model": "m",
                "model_file": "f",
                "temperature": 0.2,
                "max_tokens": 140,
                "context_length": 2048,
                "knowledge_base_path": kb_dir,
                "top_k": 1,
                "chunk_size_words": 50,
                "embedding_model": "test-model",
                "retrieval_mode": "hybrid",
                "hybrid_alpha": 0.5,
            }
            fake_res = [SimpleNamespace(source="doc.md", chunk_index=1, score=0.9, bm25_score=1.0, vector_score=0.8, text="RAG grounds answers.")]
            with patch("src.pipeline.retrieve", return_value=fake_res), patch(
                "src.generator.load_gguf_model", return_value=fake_llm
            ):
                res = answer_question("What is RAG?", config)
            self.assertEqual(
                res["usage"],
                {"prompt_tokens": 42, "completion_tokens": 5, "total_tokens": 47},
            )

            # Verify zero-token raw usage and legacy answer_cache.json entries still compute non-zero counts
            from src.generator import build_usage
            from src.pipeline import answer_cache_key, read_cached_answer

            fallback_usage = build_usage(
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "What is hybrid retrieval?",
                "It blends BM25 and dense embeddings.",
            )
            self.assertGreater(fallback_usage["prompt_tokens"], 0)
            self.assertGreater(fallback_usage["completion_tokens"], 0)
            self.assertEqual(
                fallback_usage["total_tokens"],
                fallback_usage["prompt_tokens"] + fallback_usage["completion_tokens"],
            )

            cache_key = answer_cache_key("What is BM25?", "hybrid", None)
            (kb_dir / "answer_cache.json").write_text(
                json.dumps({
                    cache_key: {
                        "answer": "BM25 ranks lexical keyword matches.",
                        "sources": [{"citation": 1, "source": "doc.md", "passage": 1, "text": "BM25 scoring details."}],
                        "retrieval_mode": "hybrid",
                    }
                }),
                encoding="utf-8",
            )
            cached = read_cached_answer(str(kb_dir), cache_key)
            self.assertIsNotNone(cached)
            self.assertGreater(cached["usage"]["prompt_tokens"], 0)
            self.assertGreater(cached["usage"]["completion_tokens"], 0)
            self.assertGreater(cached["usage"]["total_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
