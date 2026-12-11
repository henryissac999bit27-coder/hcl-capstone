"""Check that your deployment accepts IMAGES, and judge the quality on a real slide.

    python scripts/test_vision.py                                      # 1 call: reads a small generated test image
    python scripts/test_vision.py --pptx "../corpus/files/slidsahre-file.pptx" --slide 3     # describe ONE real slide
"""
import argparse
import io
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.qa_generator import build_api  # noqa: E402
from src.utils import load_config  # noqa: E402
from src.vision import describe_pptx, image_message  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
api = build_api(cfg["qa_generation"], tempfile.mkdtemp())

ap = argparse.ArgumentParser()
ap.add_argument("--pptx")
ap.add_argument("--slide", type=int, default=1)
a = ap.parse_args()

if a.pptx:
    els, st = describe_pptx(Path(a.pptx), cfg, api, only_slide=a.slide)
    print("stats:", st)
    mine = [e for e in els if e["page"] == a.slide]
    print("\n--- text found / description of slide", a.slide, "---")
    for e in mine:
        print(e["text"], "\n")
    if not mine:
        print("Nothing found on this slide: no extractable text and no usable picture (or the model said NO_CONTENT).")
    sys.exit(0)

from PIL import Image, ImageDraw, ImageFont  # noqa: E402
im = Image.new("RGB", (900, 300), "white")
d = ImageDraw.Draw(im)
f = ImageFont.load_default(size=46)
d.text((30, 40), "INVOICE No. 4821", fill="black", font=f)
d.text((30, 130), "Total due: 1,250 EUR", fill="black", font=f)
buf = io.BytesIO()
im.save(buf, "JPEG")
reply = api.chat([{"role": "user", "content": image_message("Transcribe all text in this image.", [buf.getvalue()])}], 0.0, 1500)
print("model reply:", reply)
ok = "4821" in reply and "1,250" in reply.replace(" ", "")
print("\nOK - the deployment reads images. Next: python main.py --step describe" if ok else
      "\nThe reply does not contain the text - the deployment may not accept images (or reasoning ate the tokens).")
