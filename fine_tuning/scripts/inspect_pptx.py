"""What is really inside the slides?   python scripts/inspect_pptx.py ../corpus/files [--slides 5]
Per slide: text characters, shape types, images the slide uses (size), background picture, vector shapes.
Tells you whether a slide can be read by `--step describe` (needs an image) or is made of vector shapes."""
import argparse
import io
from collections import Counter
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


def walk(shapes):
    for sh in shapes:
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from walk(sh.shapes)
        else:
            yield sh


ap = argparse.ArgumentParser()
ap.add_argument("folder", nargs="?", default="../corpus/files")
ap.add_argument("--slides", type=int, default=5, help="how many slides per deck to show in detail")
a = ap.parse_args()

for f in sorted(x for x in Path(a.folder).glob("*.pptx") if not x.name.startswith(("~$", "."))):
    try:
        prs = Presentation(str(f))
    except Exception as e:
        print(f"\n=== {f.name}: CANNOT OPEN ({e.__class__.__name__}) - is it open in PowerPoint, or damaged?")
        continue
    total_img_slides = total_text_slides = total_vector = 0
    print(f"\n=== {f.name}: {len(prs.slides)} slides")
    for i, slide in enumerate(prs.slides, start=1):
        types, chars = Counter(), 0
        for sh in walk(slide.shapes):
            types[str(sh.shape_type).split(".")[-1].split(" ")[0]] += 1
            if getattr(sh, "has_text_frame", False) and sh.has_text_frame:
                chars += len(sh.text_frame.text.strip())
        imgs = []
        for rel in slide.part.rels.values():
            if not getattr(rel, "is_external", False) and rel.reltype.endswith("/image"):
                blob = rel.target_part.blob
                try:
                    from PIL import Image
                    w, h = Image.open(io.BytesIO(blob)).size
                    imgs.append(f"{w}x{h}px/{len(blob) // 1024}KB")
                except Exception:
                    imgs.append(f"unreadable({rel.target_part.partname.split('.')[-1]})/{len(blob) // 1024}KB")
        xml = etree.tostring(slide._element).decode()
        bg = "<p:bg>" in xml and "blip" in xml.split("</p:bg>")[0] if "<p:bg>" in xml else False
        vector = types.get("FREEFORM", 0)
        total_img_slides += bool(imgs)
        total_text_slides += chars >= 80
        total_vector += vector > 5
        if i <= a.slides:
            print(f"  slide {i}: text={chars} chars | shapes={dict(types)} | images={imgs or 'none'} | "
                  f"background picture={'yes' if bg else 'no'} | freeform shapes={vector}")
    print(f"  -> slides with real text: {total_text_slides}, with images: {total_img_slides}, "
          f"mostly vector shapes: {total_vector} (of {len(prs.slides)})")
    if total_text_slides == 0 and total_img_slides == 0:
        print("  !! no text and no images: the slides are drawn as vector shapes -> `describe` cannot read them")
