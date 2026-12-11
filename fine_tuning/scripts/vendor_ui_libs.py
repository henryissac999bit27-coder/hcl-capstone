"""Download React into api_server/static/vendor/ so the chat page works with NO internet (run once, needs internet).

    python scripts/vendor_ui_libs.py
"""
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "api_server" / "static" / "vendor"
BASE = "https://cdnjs.cloudflare.com/ajax/libs"
FILES = {"react.production.min.js": f"{BASE}/react/18.3.1/umd/react.production.min.js",
         "react-dom.production.min.js": f"{BASE}/react-dom/18.3.1/umd/react-dom.production.min.js"}

OUT.mkdir(parents=True, exist_ok=True)
for name, url in FILES.items():
    data = urllib.request.urlopen(url, timeout=60).read()
    if len(data) < 5000:
        raise SystemExit(f"{name}: download looks wrong ({len(data)} bytes)")
    (OUT / name).write_bytes(data)
    print(f"saved {OUT / name}  ({len(data) // 1024} KB)")
print("Done. The page now loads React from this folder; the CDN is only a fallback.")
