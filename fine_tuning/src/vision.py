"""Describe image-only slides with a vision-capable model (fallback until Sivaselvan's image_describer exists).

Stage 1 (`main.py --step describe`): for every PPTX slide with (almost) no extractable text, send the slide picture(s)
to the vision model and store its faithful TEXT version of the slide in data/parsed/<file>.json (agreed element format).
Stage 2 (`--step chunks`, `--step qa`, ...): that text is chunked and turned into QA pairs like any other text.

Why two stages instead of asking questions directly about the image?
  * the quality filter can check every answer against the text (support check, coverage, leakage),
  * the fine-tuned SLM and the RAG retriever work on text, so the slide content must exist as text anyway,
  * each slide is described once (cached) instead of once per question style.
"""
from __future__ import annotations

import base64
import hashlib
import io
import re
from collections import Counter
from pathlib import Path

from .data_loader import _el, _iter_shapes, extract_pptx
from .qa_generator import build_api, render
from .utils import get_logger

log = get_logger("vision")


def _to_jpeg(blob: bytes, max_side: int) -> bytes:
    from PIL import Image
    im = Image.open(io.BytesIO(blob))
    im.load()
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[3])
        im = bg
    else:
        im = im.convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _slide_image_blobs(slide) -> list:
    """Every image the slide uses, wherever it sits: picture objects, picture-filled shapes AND slide backgrounds
    (SlideShare / PDF exports usually put the whole slide image in the background)."""
    seen, out = set(), []
    for rel in slide.part.rels.values():
        if getattr(rel, "is_external", False) or not rel.reltype.endswith("/image"):
            continue
        blob = rel.target_part.blob
        h = hashlib.md5(blob).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(blob)
    return out


def slide_pictures(slide, vcfg: dict, slide_area: int = 0):
    """Largest images of a slide as JPEG bytes. Returns (jpegs, number_of_unreadable_images)."""
    cands, bad = [], 0
    for blob in _slide_image_blobs(slide):
        if len(blob) < vcfg.get("min_image_bytes", 3000):
            continue                                    # tiny icons
        try:
            from PIL import Image
            w, h = Image.open(io.BytesIO(blob)).size
        except Exception:                               # e.g. EMF / WMF / SVG vector images
            bad += 1
            continue
        if w * h < vcfg.get("min_image_pixels", 90000):
            continue                                    # logos / small decorations
        cands.append((w * h, blob))
    cands.sort(key=lambda x: -x[0])
    out = []
    for _, blob in cands[:vcfg.get("max_images_per_slide", 3)]:
        try:
            out.append(_to_jpeg(blob, vcfg.get("max_image_side", 1600)))
        except Exception:
            bad += 1
    return out, bad


def image_message(text: str, jpegs: list, detail: str = "high") -> list:
    """OpenAI-style multimodal content: one text part + one image part per picture."""
    content = [{"type": "text", "text": text}]
    for b in jpegs:
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(b).decode(), "detail": detail}})
    return content


def describe_images(api, jpegs: list, source_file: str, slide_no: int, cfg: dict) -> str:
    v = cfg.get("vision", {})
    user = render(cfg["prompts"]["slide_describe_user"], source_file=source_file, slide_no=slide_no)
    msgs = [{"role": "system", "content": cfg["prompts"]["slide_describe_system"].strip()},
            {"role": "user", "content": image_message(user, jpegs, v.get("image_detail", "high"))}]
    text = api.chat(msgs, 0.0, v.get("max_tokens", 4000))
    text = re.sub(r"```(?:markdown|md|text)?", "", text).strip()
    return "" if text.upper().startswith("NO_CONTENT") else text


def _title(desc: str) -> str:
    m = re.match(r"\s*slide title:\s*(.+)", desc, re.I)
    t = m.group(1).strip() if m else ""
    return "" if t.lower() in ("(none)", "none") else t


def describe_pptx(path: Path, cfg: dict, api, only_slide: int | None = None):
    """Returns (elements, stats): normal text elements + one description element per image-only slide."""
    from pptx import Presentation
    vcfg = cfg["vision"]
    base = extract_pptx(path)
    chars = Counter()
    for e in base:
        chars[e["page"]] += len(e["text"])
    extra, st = [], Counter()
    prs = Presentation(str(path))
    slide_area = int(prs.slide_width or 0) * int(prs.slide_height or 0)
    for i, slide in enumerate(prs.slides, start=1):
        if only_slide and i != only_slide:
            continue
        st["slides"] += 1
        if chars[i] >= vcfg.get("text_threshold_chars", 80) and not only_slide:
            st["has_text"] += 1
            continue
        jpegs, bad = slide_pictures(slide, vcfg, slide_area)
        st["unreadable_pictures"] += bad
        if not jpegs:
            st["no_picture"] += 1
            continue
        try:
            desc = describe_images(api, jpegs, path.name, i, cfg)
        except RuntimeError as e:
            if "HTTP 400" in str(e) or "HTTP 413" in str(e):    # one bad image must not stop the whole deck
                log.warning("slide %d of %s rejected by the API: %s", i, path.name, str(e)[:200])
                st["failed"] += 1
                continue
            raise
        if not desc:
            st["no_content"] += 1
            continue
        extra.append(_el("text", desc, path.name, f"slide {i}", page=i, section_path=_title(desc)))
        st["described"] += 1
    return sorted(base + extra, key=lambda e: e["page"] or 0), dict(st)


def describe_corpus(cfg: dict, corpus_dir: Path, parsed_dir: Path, cache_dir, limit=None, force=False):
    """Describes every PPTX that needs it; writes <parsed_dir>/<file>.json. Returns a report list."""
    import json
    files = sorted(f for f in Path(corpus_dir).glob("*.pptx") if not f.name.startswith(("~$", ".")))[:limit]
    report, api = [], None
    for f in files:
        out = Path(parsed_dir) / f"{f.name}.json"
        if out.exists() and not force:
            report.append({"doc": f.name, "status": "already described (use --force to redo)", "stats": {}})
            continue
        api = api or build_api(cfg["qa_generation"], cache_dir)
        try:
            els, st = describe_pptx(f, cfg, api)
        except RuntimeError:
            raise                                   # API problems (key, deployment, quota) must stop the run
        except Exception as e:                      # a broken file must not stop the other decks
            report.append({"doc": f.name, "status": f"ERROR reading the file: {e!r}", "stats": {}})
            continue
        if st.get("described"):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"elements": els, "meta": {"described_by": f"{cfg['qa_generation']['provider']}:{api.model}",
                                                                 "stats": st}}, ensure_ascii=False, indent=1), encoding="utf-8")
            report.append({"doc": f.name, "status": "described", "stats": st})
        else:
            report.append({"doc": f.name, "status": "nothing to describe (has real text, or no readable pictures)", "stats": st})
    return report
