import numpy as np


def compute_claim_score(claim: dict, method: str = "hybrid_mean", weights: dict | None = None) -> float:
    """Computes a scalar confidence score in [0, 1] for an atomic claim."""
    if method in ("self_consistency", "norm_logprob", "nli_entailment"):
        return float(claim[method])

    if method == "hybrid_mean":
        w = weights or {"self_consistency": 0.4, "norm_logprob": 0.2, "nli_entailment": 0.4}
        score = (
            w.get("self_consistency", 0.0) * float(claim["self_consistency"])
            + w.get("norm_logprob", 0.0) * float(claim["norm_logprob"])
            + w.get("nli_entailment", 0.0) * float(claim["nli_entailment"])
        )
        return float(np.clip(score, 0.0, 1.0))

    raise ValueError(f"Unknown UQ method: {method}")


def attach_scores(records: list[dict], method: str = "hybrid_mean", weights: dict | None = None) -> list[dict]:
    """Attaches unified 'confidence' scores to all claims in a dataset."""
    scored_records = []
    for rec in records:
        new_claims = []
        for c in rec["claims"]:
            c_copy = dict(c)
            c_copy["confidence"] = compute_claim_score(c_copy, method=method, weights=weights)
            new_claims.append(c_copy)
        scored_records.append({**rec, "claims": new_claims})
    return scored_records
