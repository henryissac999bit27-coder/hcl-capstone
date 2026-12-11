"""Send ONE tiny request through the provider set in config.yaml.   python scripts/test_provider.py
Use it after filling endpoint/deployment/key, before the big run."""
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.qa_generator import FreeLLMAPI  # noqa: E402
from src.utils import load_config  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
qa = cfg["qa_generation"]
api = FreeLLMAPI(qa["providers"][qa["provider"]], tempfile.mkdtemp(), 0)
print("provider:", qa["provider"], "| model/deployment:", api.model, "| url:", api.url)
reply = api.chat([{"role": "user", "content": 'Reply with exactly this JSON: [{"question":"2+2?","answer":"4"}]'}], 0.0, 1000)
print("reply:", reply)
print("\nOK - the provider works. Next: python main.py --step chunks")
