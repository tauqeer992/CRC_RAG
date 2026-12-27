import numpy as np


def response_false_discovery_loss(claims: list[dict], threshold: float) -> tuple[float, float]:
    """
    Computes (loss, utility) for a single RAG response at confidence threshold lambda.
    - Loss: fraction of retained claims that are unsupported (hallucinated).
            If 0 claims are retained, loss = 0.0 (safe abstention).
    - Utility (Recall): fraction of true supported claims retained.
    """
    retained = [c for c in claims if c["confidence"] >= threshold]
    total_true = sum(1 for c in claims if c["is_supported"])

    if len(retained) == 0:
        loss = 0.0
        utility = 0.0 if total_true > 0 else 1.0
        return loss, utility

    false_retained = sum(1 for c in retained if not c["is_supported"])
    true_retained = sum(1 for c in retained if c["is_supported"])

    loss = false_retained / len(retained)
    utility = (true_retained / total_true) if total_true > 0 else 1.0
    return loss, utility


def calibrate_split_crc(
    cal_records: list[dict],
    alpha: float,
    grid_resolution: int = 200,
    loss_bound: float = 1.0,
) -> float:
    """
    Finds the smallest threshold lambda_hat guaranteeing finite-sample risk control:
        (n / (n + 1)) * R_hat(lambda) + (B / (n + 1)) <= alpha
    Note: To strictly guarantee monotonicity in empirical risk when FDR can fluctuate slightly
    at very high thresholds, we take the upper envelope (cumulative max from right to left).
    """
    n = len(cal_records)
    if n == 0:
        raise ValueError("Calibration set cannot be empty.")

    lambdas = np.linspace(0.0, 1.0, grid_resolution)
    emp_risks = np.zeros(grid_resolution)

    for idx, lam in enumerate(lambdas):
        losses = [response_false_discovery_loss(r["claims"], lam)[0] for r in cal_records]
        emp_risks[idx] = float(np.mean(losses))

    # Monotone envelope from high threshold (1.0) down to low threshold (0.0)
    monotone_risks = np.maximum.accumulate(emp_risks[::-1])[::-1]
    adjusted_risks = (n / (n + 1.0)) * monotone_risks + (loss_bound / (n + 1.0))

    valid_indices = np.where(adjusted_risks <= alpha)[0]
    if len(valid_indices) == 0:
        return 1.0
    return float(lambdas[valid_indices[0]])


def run_online_adaptive_crc(
    stream_records: list[dict],
    alpha: float,
    init_lambda: float = 0.5,
    gamma: float = 0.02,
) -> dict:
    """
    Adaptive Conformal Risk Control (online gradient-style threshold update)
    for non-exchangeable / distribution-shifted streams:
        lambda_{t+1} = clip(lambda_t + gamma * (L_t - alpha), 0, 1)
    """
    lam = init_lambda
    losses, utilities, thresholds = [], [], []

    for rec in stream_records:
        thresholds.append(lam)
        loss_t, util_t = response_false_discovery_loss(rec["claims"], lam)
        losses.append(loss_t)
        utilities.append(util_t)
        lam = float(np.clip(lam + gamma * (loss_t - alpha), 0.0, 1.0))

    return {
        "mean_risk": float(np.mean(losses)),
        "mean_utility": float(np.mean(utilities)),
        "losses": losses,
        "utilities": utilities,
        "thresholds": thresholds,
    }
