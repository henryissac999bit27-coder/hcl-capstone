
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

print("Endpoint loaded:", bool(os.getenv("AZURE_OPENAI_ENDPOINT")))
print("Key loaded:", bool(os.getenv("AZURE_OPENAI_KEY")))
print("Deployment loaded:", bool(os.getenv("AZURE_OPENAI_DEPLOYMENT")))
# Read Azure credentials from environment variables
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")


# Connect to Azure GPT-5-mini
client = OpenAI(
    base_url=f"{endpoint}/openai/v1/",
    api_key=api_key
)


def test_judge():
    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "user",
                "content": "Reply with: GPT-5-mini judge is working!"
            }
        ]
    )

    return response.choices[0].message.content


import json


def evaluate_response(question, answer, contexts=None):
    """
    Evaluate a chatbot response using GPT-5-mini.

    If contexts are available (RAG chatbot):
        Evaluate groundedness, context relevance and hallucination risk.

    If contexts are unavailable (Henry):
        Evaluate answer relevance only.
    """

    has_contexts = bool(contexts)

    if has_contexts:
        context_text = json.dumps(contexts, ensure_ascii=False, default=str)
    else:
        context_text = "No retrieved contexts were provided."

    prompt = f"""
You are an expert evaluator of chatbot responses.

Evaluate the chatbot response using the information below.

QUESTION:
{question}

CHATBOT ANSWER:
{answer}

RETRIEVED CONTEXTS:
{context_text}

Evaluate these metrics:

1. answer_relevance:
Does the answer directly and adequately address the question?

2. groundedness:
If retrieved contexts are available, is the answer supported
by those contexts?
If no contexts are available, return null.

3. context_relevance:
If retrieved contexts are available, are they relevant to
answering the question?
If no contexts are available, return null.

4. hallucination_risk:
If retrieved contexts are available, does the answer contain
claims unsupported by them?
If no contexts are available, return null.

Give scores between 0.0 and 1.0.
For hallucination_risk, 0.0 means low risk and 1.0 means high risk.

Return ONLY valid JSON in this exact structure:

{{
    "answer_relevance": 0.0,
    "groundedness": null,
    "context_relevance": null,
    "hallucination_risk": null,
    "explanation": "Brief explanation of the evaluation"
}}
"""

    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"}
    )

    result = json.loads(response.choices[0].message.content)

    return result
