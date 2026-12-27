# Conformal Risk Control for RAG Factuality

Reproducible research demonstration of response-level false-discovery risk control for retrieval-augmented generation (RAG). This repository retains the original supplied scripts and adds **30-seed statistical evaluation**, shaded variability bands, descriptive confidence/overconfidence diagnostics, and pytest tests.

## Important data provenance

`data/sample_rag_traces.json` contains **600 records** (450 `in_distribution`, 150 `shifted_domain`) with generic placeholder claim text. These are **demonstration traces**, not verified real LLM outputs or a benchmark of deployed LLM factuality. The original `docs/` CSV and PNG are preserved as user-provided historical artifacts; they are not regenerated evidence. Do not report demonstration results as real LLM measurements.

## Setup

Python 3.10+ recommended. From repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run_experiment.py
python -m scripts.run_30_seeds --seeds 30
```

Outputs: `outputs/tables/seed_level_results.csv`, `seed_summary.csv`, `confidence_reliability_bins.csv`, `confidence_diagnostics.json`; figures in `outputs/plots/`.

## Methods and interpretation

- The unit of splitting is the **response**; a fresh seeded 50/50 calibration/test partition of in-distribution responses is drawn for each seed (42 to 71 by default). No claims from a response are split across partitions.
- CRC threshold calibration uses the supplied grid-based implementation and response-level false-discovery loss. The naive comparison uses threshold `1-alpha`.
- Shaded bands are **empirical 2.5th and 97.5th percentiles across 30 overlapping random splits**, not formal 95% confidence intervals or CRC theoretical guarantees. Seed replicates share data and are dependent.
- `fraction_exceeding_target` reports the fraction of these 30 test splits whose *observed* risk exceeds alpha. An empirical exceedance does not by itself disprove an expected-risk guarantee.
- Confidence diagnostics report score-bin support frequency, expected calibration error (ECE), Brier score, and unsupported claims scoring >= 0.8. The hybrid score is **not guaranteed to be a calibrated probability**, so ECE/Brier are descriptive only. No model or probability calibration is fitted; no real-world overconfidence claim is established.
- The zero-retained-claims convention assigns loss 0. For zero supported claims, recall is defined as 1 (matching the original implementation).
- Original CRC calibration returns threshold 1.0 if no candidate satisfies its criterion. This is a fallback, **not proof of feasible risk control**; confidence scores equal to 1.0 may still retain claims. Verify the risk-control assumptions and loss monotonicity before claiming formal guarantees.
- The optional shifted-domain online experiment is exploratory, and the supplied online update is **not a demonstrated finite-sample guarantee under arbitrary distribution shift**.

## Replacing demonstration data with real LLM traces

Use `collect_traces.py` as a **schema template** (it does not call an API). Supply actual response text, atomic claims, evidence-backed `is_supported` labels, and scores `self_consistency`, `norm_logprob`, `nli_entailment` in [0,1]. Record model, dataset, prompt, annotation protocol, and provenance separately. Update `configs/experiment.yaml` `data.traces_path`. Preserve independent test data and avoid tuning scoring/calibration on the held-out test set.

## Repository map

- `src/`: original CRC, evaluation, scoring plus multiseed statistics
- `scripts/run_30_seeds.py`: repeatable experiment and plots
- `configs/experiment.yaml`: experimental configuration
- `data/`: demonstration traces
- `tests/`: pytest unit tests
- `docs/`: original supplied summary and plot
- `run_experiment.py`: original single-split runner

## Limitations

This is a reproducible research **demonstration**, not a validated production factuality system. No real LLM API is contacted. Original code and figures are preserved to enable comparison. See `docs/REPRODUCIBILITY.md`.
