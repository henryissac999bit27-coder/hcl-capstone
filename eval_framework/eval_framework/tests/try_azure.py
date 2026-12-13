"""Ask the judge model one simple question, to confirm your endpoint + key work.
Run from the eval_framework folder:   python tests/try_azure.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from judge.azure_client import AzureJudgeClient, load_env

print(".env found at:", load_env() or "NOT FOUND")
c = AzureJudgeClient()
print("Calling:", c.url, "| model:", c.deployment)
out = c.ask("Reply with exactly this JSON and nothing else: {\"ok\": true, \"word\": \"hello\"}")
print("Model said:", out["text"])
print("Tokens used:", out["tokens"])
print("SUCCESS - the judge connection works")
