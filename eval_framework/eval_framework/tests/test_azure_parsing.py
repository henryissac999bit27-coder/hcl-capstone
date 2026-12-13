import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from judge.azure_client import _responses_url, extract_text
u = "https://x.services.ai.azure.com/openai/v1/responses"
assert _responses_url(u) == u
assert _responses_url("https://x.services.ai.azure.com/") == u
assert _responses_url("https://x.services.ai.azure.com/openai/v1/") == u
reply = {"output": [{"type": "reasoning", "summary": []}, {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}]}
assert extract_text(reply) == "hi" and extract_text({"output_text": "yo"}) == "yo"
print("ok azure url + reply parsing\nALL PASS")
