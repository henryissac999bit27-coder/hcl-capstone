"""Load the corpus as chunks.

Preferred: read Sivaselvan's parsed JSON (data/parsed/<file>.json) so we use the SAME chunks as
the RAG project. FALLBACK (so you are never blocked): a simple extractor + chunker in this file.

Element format (proposal for DECISIONS.md #6; adjust to what is agreed with Sivaselvan):
  {"type": "text|table|image", "text": str, "source_doc": str, "page": int|None,
   "location": "page 3" | "slide 2" | "<section path>", "section_path": str, "image_path": str|None}
The fallback extractor does NOT handle images, and only detects tables in DOCX/PPTX.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .utils import resolve
from .qa_generator import IMAGE_TYPES

SUPPORTED = {".pdf", ".docx", ".pptx"}


def _el(type_, text, doc, location, page=None, section_path="", image_path=None) -> dict:
    return {"type": type_, "text": text, "source_doc": doc, "page": page,
            "location": location, "section_path": section_path, "image_path": image_path}


def _table_to_markdown(rows) -> str:
    rows = [[" ".join(str(c).split()).replace("|", "/") for c in r] for r in rows if r]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join("---" for _ in range(width)) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


# ----------------------------------------------------------------- extractors
def extract_pdf(path: Path) -> list:
    try:
        import pymupdf as fitz  # newer name
    except ImportError:
        import fitz  # PyMuPDF (older name)
    els = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            for b in page.get_text("blocks", sort=True):
                if b[6] != 0:          # 0 = text block, 1 = image block
                    continue
                text = " ".join(b[4].split())
                if text:
                    els.append(_el("text", text, path.name, f"page {i}", page=i))
    return els


def extract_docx(path: Path) -> list:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc, els, stack = Document(str(path)), [], []
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, doc)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            m = re.match(r"Heading (\d+)", style)
            if m:
                level = int(m.group(1))
                stack = stack[: level - 1] + [text]
            sec = " > ".join(stack)
            els.append(_el("text", text, path.name, sec or "start of document", section_path=sec))
        elif tag == "tbl":
            t = Table(child, doc)
            md = _table_to_markdown([[c.text for c in row.cells] for row in t.rows])
            if md:
                sec = " > ".join(stack)
                els.append(_el("table", md, path.name, sec or "start of document", section_path=sec))
    return els


def _iter_shapes(shapes):
    """Yield every shape, entering grouped shapes (text is often hidden inside groups)."""
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    for sh in shapes:
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(sh.shapes)
        else:
            yield sh


def extract_pptx(path: Path, describer=None, images_cfg=None) -> list:
    """Text, tables and notes of every slide. Slides made of PICTURES (typical SlideShare exports) are sent to a
    vision model through `describer(blob, content_type) -> text`; the description becomes a normal text element."""
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    icfg = images_cfg or {}
    prs, per_slide, pending = Presentation(str(path)), [], []        # pending: (slide index, blob, content type)
    for i, slide in enumerate(prs.slides, start=1):
        els, pics = [], []
        title = ""
        if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
            title = slide.shapes.title.text.strip()
        loc = f"slide {i}"
        for shape in _iter_shapes(slide.shapes):
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                text = "\n".join(p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip())
                if text:
                    els.append(_el("text", text, path.name, loc, page=i, section_path=title))
            elif getattr(shape, "has_table", False) and shape.has_table:
                md = _table_to_markdown([[c.text for c in r.cells] for r in shape.table.rows])
                if md:
                    els.append(_el("table", md, path.name, loc, page=i, section_path=title))
            elif shape.shape_type == MSO_SHAPE_TYPE.PICTURE or hasattr(shape, "image"):
                try:
                    img = shape.image
                    if len(img.blob) >= icfg.get("min_image_bytes", 8000):   # skip logos / bullets
                        pics.append((img.blob, img.content_type))
                except Exception:
                    pass
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                els.append(_el("text", "Speaker notes: " + notes, path.name, loc, page=i, section_path=title))
        per_slide.append((els, title))
        if describer is not None:
            for blob, ctype in sorted(pics, key=lambda x: -len(x[0]))[: icfg.get("max_images_per_slide", 3)]:
                pending.append((i - 1, blob, ctype))

    if pending:
        from concurrent.futures import ThreadPoolExecutor

        def run(item):
            idx, blob, ctype = item
            if ctype not in IMAGE_TYPES:
                log_warn(f"{path.name} slide {idx + 1}: image type {ctype} is not supported by the vision API - skipped")
                return ""
            try:
                return describer(blob, ctype) or ""
            except RuntimeError as e:
                log_warn(f"{path.name} slide {idx + 1}: image description failed: {str(e)[:200]}")
                return ""

        with ThreadPoolExecutor(max_workers=max(1, int(icfg.get("workers", 4)))) as pool:
            texts = list(pool.map(run, pending))
        for (idx, _b, _c), text in zip(pending, texts):
            text = text.strip()
            if len(text) > 3 and text.upper() != "NONE":
                els, title = per_slide[idx]
                e = _el("text", text, path.name, f"slide {idx + 1}", page=idx + 1, section_path=title)
                e["from_image"] = True
                els.append(e)
    return [e for els, _t in per_slide for e in els]


def log_warn(msg: str) -> None:
    import logging
    logging.getLogger("data_loader").warning(msg)


def extract_document(path: Path, describer=None, images_cfg=None) -> list:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path)
    if ext == ".docx":
        return extract_docx(path)
    if ext == ".pptx":
        return extract_pptx(path, describer, images_cfg)
    raise ValueError(f"Unsupported file type: {path.name}")


def load_parsed_json(parsed_dir: Path, file_name: str):
    """Return normalised elements from Sivaselvan's parser output, or None if not available yet."""
    p = Path(parsed_dir) / f"{file_name}.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    els = data["elements"] if isinstance(data, dict) else data
    out = []
    for e in els:
        e = dict(e)
        e.setdefault("source_doc", file_name)
        e.setdefault("section_path", "")
        e.setdefault("image_path", None)
        if not e.get("location"):
            e["location"] = f"page {e['page']}" if e.get("page") else (e["section_path"] or "")
        out.append(e)
    return out


# -------------------------------------------------------------------- chunker
def _split_long_text(text: str, max_chars: int) -> list:
    """Split on sentence boundaries; a single sentence is never cut."""
    pieces, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        if cur and len(cur) + 1 + len(s) > max_chars:
            pieces.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def _split_table(md: str, max_chars: int) -> list:
    """Keep a table whole; if too big, split by rows and repeat the header in every piece."""
    lines = md.split("\n")
    if len(md) <= max_chars or len(lines) < 4:
        return [md]
    header, rows = lines[:2], lines[2:]
    out, cur = [], list(header)
    for r in rows:
        if len(cur) > 2 and len("\n".join(cur + [r])) > max_chars:
            out.append("\n".join(cur))
            cur = list(header)
        cur.append(r)
    if len(cur) > 2:
        out.append("\n".join(cur))
    return out


def build_chunks(elements: list, max_chars: int = 1500, min_chars: int = 40) -> list:
    chunks, buf, st = [], [], {"doc": None, "loc": None, "sec": None}

    def flush():
        if not buf:
            return
        text = "\n".join(buf).strip()
        buf.clear()
        if len(text) >= min_chars:
            chunks.append({"type": "text", "text": text, "source_doc": st["doc"],
                           "location": st["loc"], "section_path": st["sec"]})

    for el in elements:
        text = (el.get("text") or "").strip()
        if not text:
            continue
        et = el.get("type", "text")
        if et in ("table", "image"):
            flush()
            for piece in (_split_table(text, max_chars) if et == "table" else [text]):
                chunks.append({"type": et, "text": piece, "source_doc": el["source_doc"],
                               "location": el.get("location", ""), "section_path": el.get("section_path", "")})
            continue
        key = {"doc": el["source_doc"], "loc": el.get("location", ""), "sec": el.get("section_path", "")}
        if buf and key != st:
            flush()
        st.update(key)
        for piece in (_split_long_text(text, max_chars) if len(text) > max_chars else [text]):
            if buf and sum(len(b) + 1 for b in buf) + len(piece) > max_chars:
                flush()
            buf.append(piece)
    flush()

    counters = {}
    for c in chunks:
        n = counters.get(c["source_doc"], 0) + 1
        counters[c["source_doc"]] = n
        c["chunk_id"] = f"{Path(c['source_doc']).stem}_{n:04d}"
    return chunks


# ------------------------------------------------------------------ top level
def make_describer(cfg: dict):
    """Vision describer built from config (images.describe + the qa_generation provider). None if switched off."""
    icfg = cfg.get("images", {})
    if not icfg.get("describe", False):
        return None
    from .qa_generator import build_api, describe_image
    api = build_api(cfg["qa_generation"], resolve(cfg, cfg["paths"]["cache_dir"]))
    prompt = cfg["prompts"]["image_describe"].strip()
    return lambda blob, ctype: describe_image(api, blob, ctype, prompt, icfg.get("max_tokens", 2000), icfg.get("detail", "high"))


def load_chunks_for_corpus(cfg: dict, limit_docs=None):
    """Returns (chunks, report). Uses parsed JSON if present, else the fallback extractor."""
    corpus_dir = resolve(cfg, cfg["paths"]["corpus_dir"])
    parsed_dir = resolve(cfg, cfg["paths"]["parsed_dir"])
    files = sorted(p for p in corpus_dir.glob("*") if p.suffix.lower() in SUPPORTED
                   and not p.name.startswith(("~$", ".")))      # skip Office lock files (~$...) and hidden files
    if limit_docs:
        files = files[:limit_docs]
    all_chunks, report = [], []
    describer, describer_tried = None, False
    for f in files:
        try:
            els = load_parsed_json(parsed_dir, f.name)
            source = "parsed_json"
            if els is None:
                if f.suffix.lower() == ".pptx" and describer is None and not describer_tried:
                    describer, describer_tried = make_describer(cfg), True      # only needed for slide decks
                els, source = extract_document(f, describer, cfg.get("images")), "fallback_extractor"
            chunks = build_chunks(els, **cfg["chunking"])
            if not chunks:
                raise ValueError("no extractable text (image-only slides or scanned pages?) - for PPTX run: python main.py --step describe")
            all_chunks += chunks
            report.append({"doc": f.name, "source": source, "elements": len(els), "chunks": len(chunks),
                           "tables": sum(c["type"] == "table" for c in chunks), "error": None})
        except Exception as e:  # keep going; show the problem in the report
            report.append({"doc": f.name, "source": None, "elements": 0, "chunks": 0, "tables": 0, "error": repr(e)})
    return all_chunks, report
