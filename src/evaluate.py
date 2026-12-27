import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.conformal_crc import calibrate_split_crc, response_false_discovery_loss


def evaluate_split_crc(
    cal_records: list[dict],
    test_records: list[dict],
    target_alphas: list[float],
    grid_resolution: int = 200,
    loss_bound: float = 1.0,
) -> pd.DataFrame:
    """Evaluates Split CRC across multiple target risk levels alpha."""
    rows = []
    for alpha in target_alphas:
        lam_hat = calibrate_split_crc(
            cal_records,
            alpha=alpha,
            grid_resolution=grid_resolution,
            loss_bound=loss_bound,
        )

        # Uncalibrated baseline: naive threshold = 1 - alpha
        naive_lam = 1.0 - alpha

        crc_metrics = [response_false_discovery_loss(r["claims"], lam_hat) for r in test_records]
        naive_metrics = [response_false_discovery_loss(r["claims"], naive_lam) for r in test_records]

        crc_risk = float(np.mean([m[0] for m in crc_metrics]))
        crc_util = float(np.mean([m[1] for m in crc_metrics]))
        naive_risk = float(np.mean([m[0] for m in naive_metrics]))
        naive_util = float(np.mean([m[1] for m in naive_metrics]))

        rows.append({
            "Target Risk (alpha)": alpha,
            "CRC Threshold (lambda_hat)": round(lam_hat, 4),
            "CRC Empirical Risk": round(crc_risk, 4),
            "CRC Fact Recall": round(crc_util, 4),
            "Risk Controlled?": crc_risk <= alpha,
            "Naive Threshold (1-alpha)": round(naive_lam, 4),
            "Naive Empirical Risk": round(naive_risk, 4),
            "Naive Fact Recall": round(naive_util, 4),
        })

    return pd.DataFrame(rows)


def plot_crc_diagnostics(df: pd.DataFrame, save_path: str) -> None:
    """Generates publication-ready Risk Control & Utility trade-off plots."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Panel 1: Target Risk vs Empirical Risk
    ax1 = axes[0]
    alphas = df["Target Risk (alpha)"]
    ax1.plot(alphas, alphas, "k--", label="Ideal Bound (Risk = alpha)")
    ax1.plot(alphas, df["CRC Empirical Risk"], "o-", linewidth=2, label="Conformal Risk Control (CRC)")
    ax1.plot(alphas, df["Naive Empirical Risk"], "s--", alpha=0.8, label="Uncalibrated Threshold (1 - alpha)")
    ax1.set_xlabel("Target Hallucination Risk (alpha)")
    ax1.set_ylabel("Empirical Hallucination Rate (Test)")
    ax1.set_title("Risk Control Verification")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    # Panel 2: Risk vs Fact Recall (Utility)
    ax2 = axes[1]
    ax2.plot(df["CRC Empirical Risk"], df["CRC Fact Recall"], "o-", linewidth=2, label="CRC Pareto Curve")
    ax2.plot(df["Naive Empirical Risk"], df["Naive Fact Recall"], "s--", alpha=0.8, label="Uncalibrated Baseline")
    ax2.set_xlabel("Empirical Hallucination Rate")
    ax2.set_ylabel("Supported Fact Recall (Utility)")
    ax2.set_title("Factuality-Coverage Trade-off")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
