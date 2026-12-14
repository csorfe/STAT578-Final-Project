# Volatility information retention: reproduction code

## Files

| File / directory | Purpose |
|---|---|
| `configs/masking_100.json`, `configs/base.json` | Final matched 100-epoch configuration and original configuration. |
| `download_data.py`, `prepare_data.py`, `data/` | Load the public French industry portfolio returns and prepare the historical features, forecasting targets, and chronological splits. |
| `risk_ssl/` | Models, loss functions, augmentations, training, forecasting probes, geometry diagnostics, and data checks. |
| `run_experiments.py`, `train.py`, `evaluate.py`, `check_setup.py` | Training and evaluation of the eight matched SSL models. |
| `evaluate_supplemental.py`, `evaluate_historical_baselines.py`, `evaluate_scale_sensitivity.py` | Forecasting baselines, additional historical probes, and scale/masking diagnostics. |
| `followups/` | Nonlinear and polar probes, seed/checkpoint checks, label scarcity, feature-weight checks, and the two task-aware objective experiments (Section 4.5). |
| `make_report_figures.py`, `export_report_values.py` | Generate the report figures and numerical tables (CSV). |
| `reproduce_report.py` | One-command reproduction workflow. |
| `requirements.txt`, `tests/` | Python dependencies and tests. |

## Run

Use Python 3.12. From the extracted folder, install dependencies and run:

```bash
python -m pip install -r requirements.txt
python reproduce_report.py
```

The default workflow reproduces the eight matched SSL experiments (seed 578, CPU, 100 epochs), forecasting baselines, and all reported follow-up experiments. It saves numerical summaries under `outputs/`, readable main tables under `outputs/report_values/`, figures under `outputs/figures/`, and follow-up logs/results under `outputs/followups/`. No LaTeX installation is needed. Training may take substantial time; completed main runs can be resumed. Use `python reproduce_report.py --smoke` for a small engineering check, or `--render-only` to regenerate figures/CSV tables after main evaluation completes. An optional `--verify-repeat` reruns the eight main experiments and compares model tensors and predictions.

The archive includes the original small, public raw input snapshot and its recorded hashes, so reproduction does not depend on revised upstream data. Source: [Kenneth French Data Library, 30 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_30_ind_port.html). No trained models, prepared datasets, experiment outputs, or report source files are included. Numerical results may vary slightly across hardware and software environments.
