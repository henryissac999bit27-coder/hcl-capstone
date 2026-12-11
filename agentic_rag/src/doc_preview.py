import hashlib
import html
import os
from pathlib import Path
import shutil
import subprocess
import uuid


def resolve_source_path(knowledge_base_path: str | Path, relative_file: str) -> Path:
    """Resolve a user-clicked source path safely inside the knowledge base root."""
    if not relative_file or not relative_file.strip():
        raise ValueError("Source file path is required.")

    kb_root = Path(knowledge_base_path).resolve()
    candidate = (kb_root / relative_file.lstrip("/\\")).resolve()
    if not candidate.is_relative_to(kb_root):
        raise ValueError("Invalid source path outside knowledge base.")
    if not candidate.is_file():
        raise FileNotFoundError(f"Source file not found: {relative_file}")
    return candidate


def to_latin_safe(text: str) -> str:
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2022": "*",
        "\u00a0": " ",
        "\u2212": "-",
        "\u2192": "->",
        "\u21d2": "=>",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def configure_pdf_fonts(pdf) -> tuple[str, bool]:
    """Use a Unicode system font when present, else built-in Helvetica."""
    regular = Path(r"C:\Windows\Fonts\arial.ttf")
    bold = Path(r"C:\Windows\Fonts\arialbd.ttf")
    if regular.is_file():
        pdf.add_font("DocFont", "", str(regular))
        if bold.is_file():
            pdf.add_font("DocFont", "B", str(bold))
        else:
            pdf.add_font("DocFont", "B", str(regular))
        return "DocFont", True
    return "Helvetica", False


def write_pdf_atomic(pdf, out_pdf: Path) -> Path:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    tmp_pdf = out_pdf.with_name(f".{out_pdf.name}.{uuid.uuid4().hex}.tmp")
    try:
        pdf.output(str(tmp_pdf))
        os.replace(tmp_pdf, out_pdf)
    finally:
        if tmp_pdf.exists():
            tmp_pdf.unlink(missing_ok=True)
    return out_pdf


def try_libreoffice_pdf(source_path: Path, out_pdf: Path) -> bool:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        return False
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(out_pdf.parent), str(source_path)],
            check=True,
            timeout=30,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        converted = out_pdf.parent / f"{source_path.stem}.pdf"
        if converted.is_file():
            os.replace(converted, out_pdf)
            return True
    except (subprocess.SubprocessError, OSError):
        return False
    return False


def create_pdf_canvas(title: str):
    from fpdf import FPDF

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(16, 16, 16)
    pdf.add_page()
    font_name, unicode_ok = configure_pdf_fonts(pdf)

    def sanitize(value: str) -> str:
        return value if unicode_ok else to_latin_safe(value)

    pdf.set_font(font_name, "B", 14)
    pdf.multi_cell(0, 8, sanitize(title), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    return pdf, font_name, sanitize


def convert_docx_to_pdf(docx_path: Path, cache_dir: Path) -> Path:
    """Convert a .docx Word file into a cached PDF on demand when clicked by the user."""
    stat = docx_path.stat()
    cache_key = hashlib.sha1(f"{docx_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")).hexdigest()
    out_pdf = cache_dir / "preview_pdfs" / f"{cache_key}.pdf"
    if out_pdf.is_file():
        return out_pdf

    if try_libreoffice_pdf(docx_path, out_pdf):
        return out_pdf

    from docx import Document

    document = Document(docx_path)
    pdf, font_name, sanitize = create_pdf_canvas(docx_path.name)

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            pdf.ln(3)
            continue
        style_name = (paragraph.style.name if paragraph.style else "") or ""
        if "Heading" in style_name or "Title" in style_name:
            pdf.ln(2)
            pdf.set_font(font_name, "B", 12)
            pdf.multi_cell(0, 6.5, sanitize(text), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        else:
            pdf.set_font(font_name, "", 10.5)
            pdf.multi_cell(0, 5.5, sanitize(text), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)

    for table in document.tables:
        pdf.ln(2)
        pdf.set_font(font_name, "", 9.5)
        for row in table.rows:
            row_text = " | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells)
            if row_text.strip(" |"):
                pdf.multi_cell(0, 5, sanitize(row_text), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    return write_pdf_atomic(pdf, out_pdf)


def convert_pptx_to_pdf(pptx_path: Path, cache_dir: Path) -> Path:
    """Convert a .pptx presentation into a cached PDF on demand when clicked by the user."""
    stat = pptx_path.stat()
    cache_key = hashlib.sha1(f"{pptx_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")).hexdigest()
    out_pdf = cache_dir / "preview_pdfs" / f"{cache_key}.pdf"
    if out_pdf.is_file():
        return out_pdf

    if try_libreoffice_pdf(pptx_path, out_pdf):
        return out_pdf

    from pptx import Presentation

    presentation = Presentation(pptx_path)
    pdf, font_name, sanitize = create_pdf_canvas(pptx_path.name)

    for idx, slide in enumerate(presentation.slides, start=1):
        pdf.set_font(font_name, "B", 12)
        pdf.multi_cell(0, 7, sanitize(f"Slide {idx}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font(font_name, "", 10.5)
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = shape.text.strip()
                if txt:
                    pdf.multi_cell(0, 5.5, sanitize(txt), new_x="LMARGIN", new_y="NEXT")
            if shape.has_table:
                for row in shape.table.rows:
                    row_txt = " | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells)
                    if row_txt.strip(" |"):
                        pdf.multi_cell(0, 5, sanitize(row_txt), new_x="LMARGIN", new_y="NEXT")
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                pdf.set_font(font_name, "B", 9.5)
                pdf.multi_cell(0, 5, sanitize("Speaker Notes:"), new_x="LMARGIN", new_y="NEXT")
                pdf.set_font(font_name, "", 9.5)
                pdf.multi_cell(0, 5, sanitize(notes), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

    return write_pdf_atomic(pdf, out_pdf)


def render_text_source_html(source_path: Path, relative_file: str) -> str:
    """Render plain text or markdown source cleanly for browser tab viewing."""
    raw = source_path.read_text(encoding="utf-8-sig", errors="replace")
    safe_title = html.escape(source_path.name)
    safe_rel = html.escape(relative_file)
    safe_body = html.escape(raw)
    download_href = f"/sources/download?file={html.escape(relative_file, quote=True)}"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title} - AI-Pedia Source</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f7f8fb; color: #20233a; }}
    .wrap {{ max-width: 860px; margin: 32px auto; padding: 28px 32px; background: #fff; border: 1px solid #e8e9f0; border-radius: 14px; box-shadow: 0 6px 20px rgba(32,35,58,0.05); }}
    .head {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; border-bottom: 1px solid #ececf2; padding-bottom: 14px; margin-bottom: 20px; }}
    .title {{ font-size: 18px; font-weight: 700; margin: 0; }}
    .sub {{ font-size: 12px; color: #7a7c91; margin-top: 4px; }}
    .btn {{ display: inline-block; padding: 8px 14px; border-radius: 8px; background: #6259bd; color: #fff; text-decoration: none; font-size: 12px; font-weight: 600; }}
    pre {{ white-space: pre-wrap; word-break: break-word; line-height: 1.7; font-size: 14px; margin: 0; font-family: inherit; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="head">
      <div>
        <div class="title">{safe_title}</div>
        <div class="sub">{safe_rel}</div>
      </div>
      <a class="btn" href="{download_href}">Download original</a>
    </div>
    <pre>{safe_body}</pre>
  </div>
</body>
</html>"""


def prepare_source_preview(
    knowledge_base_path: str | Path,
    relative_file: str,
    cache_dir: str | Path,
) -> tuple[str, Path | str]:
    """Return ('pdf', Path), ('html', str), or ('raw', Path) for user source viewing only."""
    target = resolve_source_path(knowledge_base_path, relative_file)
    cache_root = Path(cache_dir)
    suffix = target.suffix.casefold()

    if suffix == ".pdf":
        return "pdf", target
    if suffix == ".docx":
        return "pdf", convert_docx_to_pdf(target, cache_root)
    if suffix == ".pptx":
        return "pdf", convert_pptx_to_pdf(target, cache_root)
    if suffix in {".md", ".markdown", ".txt"}:
        return "html", render_text_source_html(target, relative_file)
    return "raw", target
