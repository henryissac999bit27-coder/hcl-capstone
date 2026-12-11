"""List the models your API key can use (Groq / Gemini / OpenRouter).  python scripts/list_models.py
Azure: models are 'deployments' - see them in the Foundry portal (Deployments page)."""
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_config  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")["qa_generation"]
prov = cfg["providers"][cfg["provider"]]
if prov.get("type") == "azure":
    sys.exit(f"Azure: use the deployment name from the Foundry portal (config says '{prov['deployment']}').")
key = os.getenv(prov["api_key_env"], "")
if not key:
    sys.exit(f"{prov['api_key_env']} is empty - check your .env")
r = requests.get(prov["base_url"].rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
print("HTTP", r.status_code)
if not r.ok:
    sys.exit(r.text[:500])
ids = sorted(m["id"] for m in r.json().get("data", []))
print(f"provider: {cfg['provider']}   set: {prov['model']}   (in list: {prov['model'] in ids})\n")
print("\n".join(ids))
