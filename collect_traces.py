"""
Template script for caching real LLM RAG responses, atomic claims, and UQ signals
using any OpenAI-compatible API (e.g., Groq, Together AI, OpenRouter, or local vLLM/llama.cpp).

Workflow:
1. Run this script once using a free cloud API or Colab GPU to generate `data/real_rag_traces.json`.
2. Point `configs/experiment.yaml` -> `traces_path` to your cached JSON file.
3. Run all Conformal Risk Control experiments locally on your laptop CPU via `run_experiment.py`.
"""
import json
import os


def format_record_template(query_id: str, domain: str, claims_with_scores: list[dict]) -> dict:
    return {
        "query_id": query_id,
        "domain": domain,
        "claims": [
            {
                "claim_id": f"{query_id}_c{idx}",
                "text": item["text"],
                "self_consistency": float(item["self_consistency"]),
                "norm_logprob": float(item["norm_logprob"]),
                "nli_entailment": float(item["nli_entailment"]),
                "is_supported": bool(item["is_supported"]),
            }
            for idx, item in enumerate(claims_with_scores)
        ],
    }


if __name__ == "__main__":
    example = format_record_template(
        query_id="demo_001",
        domain="in_distribution",
        claims_with_scores=[
            {
                "text": "Conformal Risk Control provides finite-sample expected loss guarantees.",
                "self_consistency": 0.95,
                "norm_logprob": 0.88,
                "nli_entailment": 0.96,
                "is_supported": True,
            },
            {
                "text": "Conformal Risk Control requires training a secondary neural network.",
                "self_consistency": 0.30,
                "norm_logprob": 0.42,
                "nli_entailment": 0.12,
                "is_supported": False,
            },
        ],
    )
    os.makedirs("data", exist_ok=True)
    print(json.dumps(example, indent=2))
