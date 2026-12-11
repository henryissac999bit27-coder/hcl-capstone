from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import uuid

import numpy as np

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx", ".pptx"}


@dataclass(frozen=True)
class Passage:
    source: str
    text: str
    chunk_index: int
    page_number: int | None = None


@dataclass(frozen=True)
class RetrievalResult:
    source: str
    text: str
    score: float
    chunk_index: int
    bm25_score: float | None = None
    vector_score: float | None = None
    page_number: int | None = None


def tokenize_text(text: str) -> list[str]:
    """Extract lowercased alphanumeric tokens from text."""
    return re.findall(r"\w+", text.casefold())


class BM25Index:
    """Okapi BM25 index for fast lexical retrieval."""

    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_tokens = [tokenize_text(doc) for doc in corpus]
        self.doc_lens = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_len = (
            sum(self.doc_lens) / self.corpus_size if self.corpus_size > 0 else 0.0
        )

        self.df: dict[str, int] = {}
        self.doc_term_freqs: list[dict[str, int]] = []
        for tokens in self.doc_tokens:
            tf: dict[str, int] = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
            self.doc_term_freqs.append(tf)
            for term in tf:
                self.df[term] = self.df.get(term, 0) + 1

        # Robertson-Spärck Jones Okapi IDF with +1.0 offset to avoid negative IDF
        self.idf: dict[str, float] = {}
        for term, freq in self.df.items():
            self.idf[term] = math.log(
                1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5)
            )

    def get_scores(self, query: str) -> np.ndarray:
        query_tokens = tokenize_text(query)
        scores = np.zeros(self.corpus_size, dtype=float)
        if not query_tokens or self.corpus_size == 0 or self.avg_doc_len == 0.0:
            return scores

        for q_term in query_tokens:
            idf = self.idf.get(q_term)
            if idf is None:
                continue

            for doc_idx, tf_dict in enumerate(self.doc_term_freqs):
                tf = tf_dict.get(q_term, 0)
                if tf == 0:
                    continue
                doc_len = self.doc_lens[doc_idx]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (
                    1.0 - self.b + self.b * (doc_len / self.avg_doc_len)
                )
                scores[doc_idx] += idf * (numerator / denominator)

        return scores


def split_into_chunks(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split text into overlapping character chunks with clean word boundaries."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    clean_text = " ".join(text.split())
    if not clean_text:
        return []
    if len(clean_text) <= chunk_size:
        return [clean_text]

    chunks = []
    start = 0
    text_len = len(clean_text)
    while start < text_len:
        raw_end = min(start + chunk_size, text_len)
        end = raw_end
        if end < text_len and not clean_text[end].isspace():
            last_space = clean_text.rfind(" ", start + max(1, chunk_size // 2), end + 1)
            if last_space > start:
                end = last_space

        chunk = clean_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if raw_end >= text_len or end >= text_len:
            break

        next_start = max(start + 1, end - chunk_overlap)
        if next_start < text_len and not clean_text[next_start - 1].isspace():
            next_space = clean_text.find(" ", next_start, min(text_len, next_start + 40))
            if next_space != -1 and next_space + 1 < end:
                next_start = next_space + 1
        start = next_start

    return chunks


def read_document_text(document: Path) -> str:
    suffix = document.suffix.casefold()
    if suffix == ".pdf":
        from pypdf import PdfReader

        text = "\n".join(
            page.extract_text() or "" for page in PdfReader(document).pages
        )
    elif suffix == ".docx":
        from docx import Document
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        word_document = Document(document)
        parts: list[str] = []
        for child in word_document.element.body:
            if isinstance(child, CT_P):
                para_text = Paragraph(child, word_document).text.strip()
                if para_text:
                    parts.append(para_text)
            elif isinstance(child, CT_Tbl):
                table = Table(child, word_document)
                for row in table.rows:
                    row_cells = [
                        " ".join(cell.text.split())
                        for cell in row.cells
                    ]
                    if any(row_cells):
                        parts.append(" | ".join(row_cells))
        text = "\n".join(parts)
    elif suffix == ".pptx":
        from pptx import Presentation

        presentation = Presentation(document)
        slide_text = []
        for slide in presentation.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    slide_text.append(shape.text)
                if shape.has_table:
                    slide_text.extend(
                        cell.text
                        for row in shape.table.rows
                        for cell in row.cells
                    )
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                slide_text.append(slide.notes_slide.notes_text_frame.text)
        text = "\n".join(slide_text)
    else:
        text = document.read_text(encoding="utf-8-sig")

    # If document has no extractable text, fall back to its stem as descriptive title
    if not text.strip():
        return document.stem.replace("-", " ").replace("_", " ")
    return text


def ocr_pptx_slide_images(document: Path, slide_numbers: list[int]) -> dict[int, str]:
    """Extract text from image-only PPTX slides using Windows built-in OCR when available."""
    if not slide_numbers or os.name != "nt":
        return {}

    import io
    import shutil
    import subprocess
    import tempfile
    import xml.etree.ElementTree as ET
    import zipfile

    powershell_bin = shutil.which("powershell")
    if not powershell_bin:
        return {}

    try:
        from PIL import Image
    except ImportError:
        return {}

    extracted: dict[int, str] = {}
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        slide_pngs: list[tuple[int, Path]] = []
        try:
            with zipfile.ZipFile(document, "r") as zf:
                names = set(zf.namelist())
                for slide_num in slide_numbers:
                    rels_name = f"ppt/slides/_rels/slide{slide_num}.xml.rels"
                    if rels_name not in names:
                        continue
                    rels = ET.fromstring(zf.read(rels_name))
                    for rel_idx, el in enumerate(rels):
                        if "image" not in el.attrib.get("Type", "").lower():
                            continue
                        target = el.attrib.get("Target", "").replace("\\", "/")
                        while target.startswith("../"):
                            target = target[3:]
                        media_path = target if target.startswith("ppt/") else f"ppt/{target.lstrip('/')}"
                        if media_path not in names:
                            continue
                        out_png = tmp_root / f"slide_{slide_num}_{rel_idx}.png"
                        Image.open(io.BytesIO(zf.read(media_path))).convert("RGB").save(out_png, format="PNG")
                        slide_pngs.append((slide_num, out_png))
        except (OSError, zipfile.BadZipFile, ET.ParseError, ValueError):
            return {}

        if not slide_pngs:
            return {}

        manifest = tmp_root / "manifest.json"
        manifest.write_text(
            json.dumps([{"slide": s, "path": str(p)} for s, p in slide_pngs]),
            encoding="utf-8",
        )
        ps_script = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }})[0]
function Await($WinRtTask, $ResultType) {{
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {{ exit 0 }}
$items = Get-Content -Raw -Path "{manifest}" | ConvertFrom-Json
$out = @()
foreach ($item in $items) {{
    $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($item.path)) ([Windows.Storage.StorageFile])
    $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    $stream.Dispose()
    $out += [PSCustomObject]@{{ slide = $item.slide; text = $res.Text }}
}}
$out | ConvertTo-Json -Compress
"""
        ps_script = "$OutputEncoding = [Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n" + ps_script
        try:
            proc = subprocess.run(
                [powershell_bin, "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
                check=False,
            )
            raw_out = (proc.stdout or "").strip()
            if proc.returncode == 0 and raw_out:
                parsed = json.loads(raw_out)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                for item in parsed:
                    s_num = int(item["slide"])
                    txt = str(item.get("text") or "").strip()
                    if txt:
                        extracted[s_num] = f"{extracted.get(s_num, '')}\n{txt}".strip()
        except (subprocess.SubprocessError, OSError, ValueError, KeyError, TypeError):
            return {}
    return extracted


def read_document_pages(document: Path) -> list[tuple[int | None, str]]:
    """Extract document text split by 1-based page/slide number when the format supports pages."""
    suffix = document.suffix.casefold()
    if suffix == ".pdf":
        from pypdf import PdfReader

        pages = [
            (page_num, page.extract_text() or "")
            for page_num, page in enumerate(PdfReader(document).pages, start=1)
        ]
        non_empty = [(num, text) for num, text in pages if text.strip()]
        if non_empty:
            return non_empty
        return [(1, document.stem.replace("-", " ").replace("_", " "))]

    if suffix == ".pptx":
        from pptx import Presentation

        presentation = Presentation(document)
        slides_by_num: dict[int, str] = {}
        empty_slide_nums: list[int] = []
        for slide_num, slide in enumerate(presentation.slides, start=1):
            slide_parts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    slide_parts.append(shape.text)
                if shape.has_table:
                    slide_parts.extend(
                        cell.text
                        for row in shape.table.rows
                        for cell in row.cells
                    )
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                slide_parts.append(slide.notes_slide.notes_text_frame.text)
            joined = "\n".join(slide_parts)
            if joined.strip():
                slides_by_num[slide_num] = joined
            else:
                empty_slide_nums.append(slide_num)

        if empty_slide_nums:
            ocr_texts = ocr_pptx_slide_images(document, empty_slide_nums)
            slides_by_num.update(ocr_texts)

        slides = [
            (num, slides_by_num[num])
            for num in sorted(slides_by_num)
            if slides_by_num[num].strip()
        ]
        if slides:
            return slides
        return [(1, document.stem.replace("-", " ").replace("_", " "))]

    return [(None, read_document_text(document))]


def corpus_fingerprint(
    documents: list[Path],
    knowledge_base: Path,
    chunk_size: int,
    chunk_overlap: int = 200,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"v4_docx_tables:char_chunk={chunk_size};overlap={chunk_overlap};".encode("utf-8"))
    for doc in documents:
        stat = doc.stat()
        rel = doc.relative_to(knowledge_base).as_posix()
        hasher.update(f"{rel}:{stat.st_size}:{stat.st_mtime_ns};".encode("utf-8"))
    return hasher.hexdigest()[:16]


@lru_cache(maxsize=4)
def load_passages(
    knowledge_base_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    cache_dir: str | None = None,
) -> list[Passage]:
    """Extract supported corpus files and split their text into overlapping character chunks."""
    knowledge_base = Path(knowledge_base_path)
    if not knowledge_base.is_dir():
        raise FileNotFoundError(
            f"Knowledge base directory does not exist: {knowledge_base}"
        )

    documents = sorted(
        path
        for path in knowledge_base.rglob("*")
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(knowledge_base).parts)
        and path.suffix.casefold() in SUPPORTED_EXTENSIONS
    )
    if not documents:
        raise ValueError(f"No supported documents found in {knowledge_base}")

    cache_file = None
    if cache_dir:
        fingerprint = corpus_fingerprint(documents, knowledge_base, chunk_size, chunk_overlap)
        cache_file = Path(cache_dir) / f"passages_{fingerprint}.json"
        if cache_file.is_file():
            try:
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                return [
                    Passage(
                        item["source"],
                        item["text"],
                        int(item["chunk_index"]),
                        int(item["page_number"]) if item.get("page_number") is not None else None,
                    )
                    for item in raw
                ]
            except (OSError, ValueError, KeyError, TypeError):
                pass

    passages = []
    for document in documents:
        relative_source = document.relative_to(knowledge_base).as_posix()
        chunk_idx = 0
        for page_number, page_text in read_document_pages(document):
            chunks = split_into_chunks(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for chunk in chunks:
                if chunk.strip():
                    chunk_idx += 1
                    passages.append(Passage(relative_source, chunk, chunk_idx, page_number))

    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_name(f".{cache_file.name}.{uuid.uuid4().hex}.tmp")
            payload = [
                {
                    "source": p.source,
                    "text": p.text,
                    "chunk_index": p.chunk_index,
                    "page_number": p.page_number,
                }
                for p in passages
            ]
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cache_file)
        except OSError:
            pass

    return passages


class SklearnVectorModel:
    """Lightweight vector space model fallback using scikit-learn when sentence-transformers is not installed."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            sublinear_tf=True,
            lowercase=True,
            norm="l2",
        )
        self.fitted = False

    def fit(self, texts: list[str]):
        self.vectorizer.fit(texts)
        self.fitted = True

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if not self.fitted:
            self.fit(texts)
        return self.vectorizer.transform(texts).toarray()


EMBEDDING_MODEL_LOCK = threading.Lock()
ENCODE_PASSAGES_LOCK = threading.Lock()
RERANKER_LOCK = threading.Lock()


@lru_cache(maxsize=2)
def cached_load_embedding_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer

        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            return SentenceTransformer(model_name)
    except (ImportError, OSError):
        return SklearnVectorModel()


def load_embedding_model(model_name: str):
    """Serialize embedding model loading so warmup and queries share one instance."""
    with EMBEDDING_MODEL_LOCK:
        return cached_load_embedding_model(model_name)


load_embedding_model.cache_clear = cached_load_embedding_model.cache_clear


@lru_cache(maxsize=2)
def cached_load_reranker_model(model_name: str):
    try:
        from sentence_transformers import CrossEncoder

        try:
            return CrossEncoder(model_name, local_files_only=True)
        except Exception:
            return CrossEncoder(model_name)
    except Exception:
        return None


def load_reranker_model(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    """Load and cache the cross-encoder reranker if available."""
    with RERANKER_LOCK:
        return cached_load_reranker_model(model_name)


load_reranker_model.cache_clear = cached_load_reranker_model.cache_clear


@lru_cache(maxsize=2)
def cached_encode_passages(
    passages_tuple: tuple[Passage, ...],
    model_name: str,
    cache_dir: str | None = None,
):
    model = load_embedding_model(model_name)
    texts = [passage.text for passage in passages_tuple]
    if isinstance(model, SklearnVectorModel):
        model.fit(texts)
        return model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    cache_file = None
    if cache_dir:
        hasher = hashlib.sha256()
        hasher.update(f"model={model_name};count={len(passages_tuple)};".encode("utf-8"))
        for passage in passages_tuple:
            hasher.update(f"{passage.source}:{passage.chunk_index}:{len(passage.text)};".encode("utf-8"))
        cache_file = Path(cache_dir) / f"embeddings_{hasher.hexdigest()[:16]}.npy"
        if cache_file.is_file():
            try:
                loaded = np.load(cache_file, allow_pickle=False)
                if loaded.shape[0] == len(passages_tuple):
                    return loaded
            except (OSError, ValueError):
                pass

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_name(f".{cache_file.name}.{uuid.uuid4().hex}.tmp.npy")
            np.save(tmp, embeddings, allow_pickle=False)
            os.replace(tmp, cache_file)
        except OSError:
            pass

    return embeddings


def encode_passages(
    passages_tuple: tuple[Passage, ...],
    model_name: str,
    cache_dir: str | None = None,
):
    """Serialize passage encoding across warmup and request threads."""
    with ENCODE_PASSAGES_LOCK:
        return cached_encode_passages(passages_tuple, model_name, cache_dir=cache_dir)


encode_passages.cache_clear = cached_encode_passages.cache_clear


@lru_cache(maxsize=2)
def build_bm25_index(
    passages_tuple: tuple[Passage, ...], k1: float = 1.5, b: float = 0.75
) -> BM25Index:
    corpus = [passage.text for passage in passages_tuple]
    return BM25Index(corpus, k1=k1, b=b)


def compute_vector_scores(
    query: str,
    passages_tuple: tuple[Passage, ...],
    model_name: str,
    cache_dir: str | None = None,
) -> np.ndarray:
    model = load_embedding_model(model_name)
    passage_embeddings = encode_passages(passages_tuple, model_name, cache_dir=cache_dir)
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    return np.asarray(passage_embeddings @ query_embedding, dtype=float).reshape(-1)


def compute_bm25_scores(
    query: str, passages_tuple: tuple[Passage, ...], k1: float = 1.5, b: float = 0.75
) -> np.ndarray:
    index = build_bm25_index(passages_tuple, k1=k1, b=b)
    return index.get_scores(query)


def min_max_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalize score array to [0.0, 1.0]."""
    if len(scores) == 0:
        return scores
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    if s_max - s_min < 1e-9:
        return np.ones_like(scores) if s_max > 0 else np.zeros_like(scores)
    return (scores - s_min) / (s_max - s_min)


def compute_rrf_scores(
    vector_scores: np.ndarray,
    bm25_scores: np.ndarray,
    alpha: float = 0.5,
    rrf_k: int = 60,
) -> np.ndarray:
    """Combine vector and BM25 rankings using Reciprocal Rank Fusion (RRF)."""
    n = len(vector_scores)
    if n == 0:
        return np.zeros(0, dtype=float)

    vector_order = np.argsort(-vector_scores)
    bm25_order = np.argsort(-bm25_scores)

    vector_ranks = np.empty(n, dtype=int)
    bm25_ranks = np.empty(n, dtype=int)

    vector_ranks[vector_order] = np.arange(1, n + 1)
    bm25_ranks[bm25_order] = np.arange(1, n + 1)

    return (alpha / (rrf_k + vector_ranks)) + ((1.0 - alpha) / (rrf_k + bm25_ranks))


def retrieve_bm25(
    query: str,
    passages: list[Passage] | tuple[Passage, ...],
    top_k: int = 4,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[RetrievalResult]:
    """Lexical retrieval using BM25 Okapi ranking."""
    if not query or not query.strip():
        raise ValueError("Question cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if not passages:
        return []

    passage_tuple = tuple(passages)
    bm25_scores = compute_bm25_scores(query, passage_tuple, k1=k1, b=b)

    ranked_indices = sorted(
        range(len(passages)),
        key=lambda i: (-float(bm25_scores[i]), passages[i].source, passages[i].chunk_index),
    )[:top_k]

    return [
        RetrievalResult(
            source=passages[i].source,
            text=passages[i].text,
            score=float(bm25_scores[i]),
            chunk_index=passages[i].chunk_index,
            bm25_score=float(bm25_scores[i]),
            vector_score=None,
            page_number=passages[i].page_number,
        )
        for i in ranked_indices
    ]


def retrieve_vector(
    query: str,
    passages: list[Passage] | tuple[Passage, ...],
    top_k: int = 4,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    cache_dir: str | None = None,
) -> list[RetrievalResult]:
    """Dense semantic retrieval using sentence embedding cosine similarity."""
    if not query or not query.strip():
        raise ValueError("Question cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if not passages:
        return []

    passage_tuple = tuple(passages)
    vector_scores = compute_vector_scores(query, passage_tuple, model_name, cache_dir=cache_dir)

    ranked_indices = sorted(
        range(len(passages)),
        key=lambda i: (-float(vector_scores[i]), passages[i].source, passages[i].chunk_index),
    )[:top_k]

    return [
        RetrievalResult(
            source=passages[i].source,
            text=passages[i].text,
            score=float(vector_scores[i]),
            chunk_index=passages[i].chunk_index,
            bm25_score=None,
            vector_score=float(vector_scores[i]),
            page_number=passages[i].page_number,
        )
        for i in ranked_indices
    ]


def rerank_passages(
    query: str,
    candidates: list[RetrievalResult],
    top_k: int,
    rerank_model: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    min_score: float = 0.08,
) -> list[RetrievalResult]:
    """Re-order candidate passages with a cross-encoder and drop low-relevance matches."""
    if not candidates or not rerank_model:
        return candidates[:top_k]

    model = load_reranker_model(rerank_model)
    if model is None:
        return candidates[:top_k]

    pairs = [(query, item.text) for item in candidates]
    try:
        raw_scores = model.predict(pairs, show_progress_bar=False)
    except TypeError:
        raw_scores = model.predict(pairs)
    except Exception:
        return candidates[:top_k]

    scored = []
    for item, raw_score in zip(candidates, raw_scores):
        clamped = max(-30.0, min(30.0, float(raw_score)))
        norm_score = round(1.0 / (1.0 + math.exp(-clamped)), 4)
        if norm_score < min_score:
            continue
        scored.append(
            (
                float(raw_score),
                RetrievalResult(
                    source=item.source,
                    text=item.text,
                    score=norm_score,
                    chunk_index=item.chunk_index,
                    bm25_score=item.bm25_score,
                    vector_score=item.vector_score,
                    page_number=item.page_number,
                ),
            )
        )

    scored.sort(key=lambda pair: -pair[0])
    return [pair[1] for pair in scored[:top_k]]


def retrieve_hybrid(
    query: str,
    passages: list[Passage] | tuple[Passage, ...],
    top_k: int = 10,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    alpha: float = 0.5,
    k1: float = 1.5,
    b: float = 0.75,
    fusion_method: str = "linear",
    cache_dir: str | None = None,
    rerank_model: str | None = None,
    use_reranker: bool = False,
    min_rerank_score: float = 0.08,
) -> list[RetrievalResult]:
    """Hybrid retrieval combining BM25 lexical search, vector embeddings, and optional reranking."""
    if not query or not query.strip():
        raise ValueError("Question cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0.0 and 1.0.")
    if not passages:
        return []

    passage_tuple = tuple(passages)
    bm25_scores = compute_bm25_scores(query, passage_tuple, k1=k1, b=b)
    vector_scores = compute_vector_scores(query, passage_tuple, model_name, cache_dir=cache_dir)

    if fusion_method == "rrf":
        combined_scores = compute_rrf_scores(
            vector_scores, bm25_scores, alpha=alpha, rrf_k=60
        )
    else:
        norm_vector = min_max_normalize(vector_scores)
        norm_bm25 = min_max_normalize(bm25_scores)
        combined_scores = (alpha * norm_vector) + ((1.0 - alpha) * norm_bm25)

    active_rerank_model = rerank_model if rerank_model else ("cross-encoder/ms-marco-MiniLM-L-6-v2" if use_reranker else None)
    candidate_limit = min(len(passages), max(top_k * 5, 50)) if active_rerank_model else top_k

    ranked_indices = sorted(
        range(len(passages)),
        key=lambda i: (-float(combined_scores[i]), passages[i].source, passages[i].chunk_index),
    )[:candidate_limit]

    candidates = [
        RetrievalResult(
            source=passages[i].source,
            text=passages[i].text,
            score=float(combined_scores[i]),
            chunk_index=passages[i].chunk_index,
            bm25_score=float(bm25_scores[i]),
            vector_score=float(vector_scores[i]),
            page_number=passages[i].page_number,
        )
        for i in ranked_indices
    ]

    if active_rerank_model and candidates:
        return rerank_passages(
            query,
            candidates,
            top_k=top_k,
            rerank_model=active_rerank_model,
            min_score=min_rerank_score,
        )
    return candidates[:top_k]


def retrieve(
    query: str,
    passages: list[Passage] | tuple[Passage, ...],
    top_k: int = 10,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    mode: str = "hybrid",
    alpha: float = 0.5,
    k1: float = 1.5,
    b: float = 0.75,
    fusion_method: str = "linear",
    cache_dir: str | None = None,
    rerank_model: str | None = None,
    use_reranker: bool = False,
    min_rerank_score: float = 0.08,
) -> list[RetrievalResult]:
    """Retrieve passages using hybrid, bm25, or vector mode."""
    normalized_mode = (mode or "hybrid").lower().strip()
    if normalized_mode == "hybrid":
        return retrieve_hybrid(
            query=query,
            passages=passages,
            top_k=top_k,
            model_name=model_name,
            alpha=alpha,
            k1=k1,
            b=b,
            fusion_method=fusion_method,
            cache_dir=cache_dir,
            rerank_model=rerank_model,
            use_reranker=use_reranker,
            min_rerank_score=min_rerank_score,
        )
    if normalized_mode == "bm25":
        return retrieve_bm25(
            query=query,
            passages=passages,
            top_k=top_k,
            k1=k1,
            b=b,
        )
    if normalized_mode == "vector":
        return retrieve_vector(
            query=query,
            passages=passages,
            top_k=top_k,
            model_name=model_name,
            cache_dir=cache_dir,
        )
    raise ValueError(f"Unknown retrieval mode: {mode}. Choose from 'hybrid', 'bm25', or 'vector'.")
