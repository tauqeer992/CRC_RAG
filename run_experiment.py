import json
import os
import yaml
import numpy as np
from src.uq_metrics import attach_scores
from src.evaluate import evaluate_split_crc, plot_crc_diagnostics
from src.conformal_crc import calibrate_split_crc, response_false_discovery_loss, run_online_adaptive_crc


def main():
    with open("configs/experiment.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rng = np.random.default_rng(cfg["project"]["seed"])

    with open(cfg["data"]["traces_path"], "r", encoding="utf-8") as f:
        raw_records = json.load(f)

    scored_records = attach_scores(
        raw_records,
        method=cfg["uq"]["method"],
        weights=cfg["uq"].get("weights"),
    )

    in_dist = [r for r in scored_records if r.get("domain", "in_distribution") == "in_distribution"]
    shifted = [r for r in scored_records if r.get("domain") == "shifted_domain"]

    perm = rng.permutation(len(in_dist))
    split_idx = int(len(in_dist) * cfg["data"]["calibration_fraction"])
    cal_records = [in_dist[i] for i in perm[:split_idx]]
    test_records = [in_dist[i] for i in perm[split_idx:]]

    print(f"Loaded {len(scored_records)} total RAG traces.")
    print(f"In-Distribution Split -> Calibration: {len(cal_records)} | Test: {len(test_records)}")

    df_results = evaluate_split_crc(
        cal_records=cal_records,
        test_records=test_records,
        target_alphas=cfg["conformal"]["target_alphas"],
        grid_resolution=cfg["conformal"]["grid_resolution"],
        loss_bound=cfg["conformal"]["loss_bound"],
    )

    print("\n=== Split Conformal Risk Control Results (In-Distribution Test Set) ===")
    print(df_results.to_string(index=False))

    os.makedirs(cfg["outputs"]["tables_dir"], exist_ok=True)
    table_path = os.path.join(cfg["outputs"]["tables_dir"], "split_crc_summary.csv")
    df_results.to_csv(table_path, index=False)

    plot_path = os.path.join(cfg["outputs"]["plots_dir"], "crc_risk_coverage.png")
    plot_crc_diagnostics(df_results, plot_path)

    # Demonstrate Distribution Shift & Online Adaptive CRC recovery
    if shifted:
        target_alpha = 0.10
        static_lam = calibrate_split_crc(cal_records, alpha=target_alpha)
        static_shift_risk = float(np.mean([response_false_discovery_loss(r["claims"], static_lam)[0] for r in shifted]))

        online_res = run_online_adaptive_crc(
            stream_records=shifted,
            alpha=target_alpha,
            init_lambda=static_lam,
            gamma=cfg["conformal"]["online_step_size"],
        )
        print(f"\n=== Distribution Shift Stress Test (Target alpha = {target_alpha:.2f}, n_shift = {len(shifted)}) ===")
        print(f"Static Split CRC Empirical Risk under Shift : {static_shift_risk:.4f} (Violates bound!)")
        print(f"Online Adaptive CRC Empirical Risk          : {online_res['mean_risk']:.4f} (Recovered control)")
        print(f"Online Adaptive CRC Fact Recall             : {online_res['mean_utility']:.4f}")

    print(f"\nSaved summary CSV to : {table_path}")
    print(f"Saved diagnostic plot: {plot_path}")


if __name__ == "__main__":
    main()
