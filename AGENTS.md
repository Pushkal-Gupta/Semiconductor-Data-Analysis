# AGENTS.md

## Project

Portfolio analysis of two semiconductor datasets: SECOM yield prediction (imbalanced
tabular, 590 sensors, LogReg / HistGradientBoosting / MLP with threshold tuning and SHAP)
and WM-811K wafer-map defect classification (small PyTorch CNN). Five notebooks tell the
story; `src/` holds small shared helpers. Metrics must respect class imbalance.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data (not needed to edit code, needed to run notebooks): SECOM `curl` commands and the
WM-811K `kagglehub` snippet are in `README.md`. Files go in `data/raw/secom/` and
`data/raw/wm811k/LSWMD.pkl`.

## Commands

No tests, linter or CI. The only check is re-running notebooks, from inside `notebooks/`:

```bash
cd notebooks/
jupyter nbconvert --to notebook --execute 02_secom_wrangling.ipynb --inplace   # writes data/processed/
jupyter nbconvert --to notebook --execute 03_secom_modeling.ipynb --inplace    # needs 02's output
jupyter nbconvert --to notebook --execute 05_wm811k_cnn.ipynb --inplace        # ~10 min on MPS
```

Same pattern for `01_secom_eda.ipynb` and `04_wm811k_eda.ipynb`. Do not run 05 unless asked.

## Layout

- `notebooks/01_secom_eda.ipynb`: SECOM exploration (`data_io`, `plots`).
- `notebooks/02_secom_wrangling.ipynb`: cleaning, split, SMOTE; writes `data/processed/` (`data_io`, `preprocessing`).
- `notebooks/03_secom_modeling.ipynb`: three models, threshold tuning, SHAP; writes `reports/secom_results.csv` (`modeling`, `plots`).
- `notebooks/04_wm811k_eda.ipynb`: wafer-map exploration (`data_io`).
- `notebooks/05_wm811k_cnn.ipynb`: CNN; writes `models/wm811k_cnn.pt`, `reports/wm811k_results.csv` (`data_io`).
- `src/data_io.py`: `load_secom`, `load_wm811k`.
- `src/preprocessing.py`: `drop_high_missing`, `drop_constant`, `drop_correlated`.
- `src/modeling.py`: `evaluate`, `tune_threshold`.
- `src/plots.py`: missingness heatmap, PR/ROC curves, confusion plot.
- `reports/`: result CSVs and the README's figures (`reports/figures/`).
- `data/raw/*/README.md`: where each dataset comes from.

## Conventions

- Notebooks add the repo root to `sys.path` and import `from src.<module> import ...`.
  They run with `notebooks/` as the working directory, so paths are `../data/...`.
- `RANDOM_STATE = 42` everywhere randomness enters (splits, SMOTE, models, torch seed).
- `src/` style: `from __future__ import annotations`, type hints, NumPy-style docstrings,
  functions return plain pandas/NumPy objects. Keep helpers small; no framework.
- Notebooks are committed with outputs, run top to bottom.
- SECOM metric is PR-AUC and tuned F1 (threshold: highest precision with recall >= 0.60);
  WM-811K metric is macro-F1. Never use accuracy as the headline on SECOM.

## Rules / don't

- Do not commit data: nothing new under `data/raw/` or `data/processed/`, no `LSWMD.pkl`.
- Do not commit new model files or overwrite `models/wm811k_cnn.pt` unless asked.
- Do not edit `reports/*.csv` or the README results tables by hand; they come from
  notebooks 03 and 05. A change that moves them needs an issue first.
- Do not hand-replace PNGs in `reports/figures/`; the notebooks do not write them.
- No rotation/flip augmentation on wafer maps without accounting for orientation.
- Do not add dependencies to `requirements.txt` without an issue.
- If you change a `src/` function, re-run every notebook that imports it (see Layout).
- Do not leave a notebook with partial or stale outputs.

## Before you finish

```bash
cd notebooks/
jupyter nbconvert --to notebook --execute <each notebook that uses what you changed>.ipynb --inplace
cd .. && git status   # no data/, no new models/, no .ipynb_checkpoints/
```
