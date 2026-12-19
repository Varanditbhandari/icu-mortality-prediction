<div align="center">

# 🏥 ICU Mortality Risk Prediction

**A stacked LightGBM + BiLSTM early-warning system for predicting in-hospital mortality from the first 48 hours of ICU vitals and labs.**

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-gradient--boosting-02569B?style=flat)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-BiLSTM-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-stacking-F7931E?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-inference%20API-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SHAP](https://img.shields.io/badge/SHAP-explainability-8A2BE2?style=flat)](https://shap.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat)](#license)

</div>

---

## Table of Contents
- [Overview](#overview)
- [Results](#results)
- [Architecture](#architecture)
- [Feature Engineering](#feature-engineering)
- [Project Structure](#project-structure)
- [API Schema](#api-schema)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Reproducibility Notes](#reproducibility-notes)

---

## Overview

This project predicts **in-hospital mortality** for ICU patients using only vitals and labs
recorded in their **first 48 hours** of admission, so it can function as a genuine early-warning
system rather than a retrospective summary.

Trained on the **PhysioNet Computing in Cardiology Challenge 2012** dataset (Set A + Set B: 8,000
ICU stays combined), with **Set C held out as a fully independent, never-trained-on prospective
test cohort** (`src/test_set_c.py`).

Because in-hospital death is only **~14%** of the cohort, **AUPRC (Area Under the
Precision-Recall Curve) is the primary metric** — AUROC is comfortably high in most clinical
imbalance settings and can mask poor performance on the minority (positive) class.

## Results

| Metric | 5-fold CV (8,000 patients) | Prospective 15% holdout (1,200 patients) |
|---|:---:|:---:|
| **AUPRC** | LightGBM `0.5558 ± 0.044` | **`~0.53 – 0.55`** (~3.7–3.9x the ~0.14 random baseline) |
| **AUROC** | `~0.868` | `~0.86` |
| **PhysioNet Event 1** (balanced sensitivity/PPV) | `~0.53` | `~0.57` |
| **Brier Loss** (calibration; lower is better) | — | `~0.085` |

Every run logs full per-fold variance, bootstrap confidence intervals, and the stacker's learned
per-model blend weights to `logs/Pipeline_execution.log`.

> **Why the range, not one decimal?** LightGBM's CV score above is bit-for-bit reproducible.
> The LSTM branch is not — CPU multi-threaded training doesn't guarantee identical floating-point
> summation order run to run, even with every available seed fixed (see
> [Reproducibility Notes](#reproducibility-notes)). This is a known characteristic of CPU-trained
> neural nets, not a defect in the ensemble logic.

<details>
<summary><strong>Project history: what this pipeline looked like before this round of fixes</strong></summary>

<br>

An earlier, unmaintained version of the feature-engineering step had regressed to **~0.42–0.48
AUPRC** — a "dashboard" commit had silently dropped missingness flags, trajectory deltas, and
derived clinical scores while renaming columns for display. Its LSTM branch was contributing
**near-zero signal (~0.14 AUPRC)**, barely above the positive rate, due to unnormalized inputs and
a loss-function mismatch. Both are fixed in the current codebase. An XGBoost third base learner
was also evaluated as a stacking addition — it gave only a marginal AUPRC gain at the cost of a
meaningfully more complex serving/training path, so the simpler two-model stack (LightGBM + LSTM)
was kept as the final design.

</details>

## Architecture

```mermaid
flowchart TD
    A["Raw PhysioNet text files\n(set-a / set-b / set-c)"] --> B["Data Pipeline\nsrc/data_pipeline.py"]
    B -->|"long-form parquet cache"| C["Feature Engineering\nsrc/features.py"]
    C --> D["Tabular matrix\n~340 features per patient"]
    C --> E["3D sequence tensor\n(patients, 48h, 12 vitals)"]

    D --> F["LightGBM\n5-fold CV + early stopping"]
    E --> G["Bidirectional LSTM\nmean+max pooling"]

    F -->|"out-of-fold probs"| H["Logistic Regression Stacker\nsrc/evaluate.py"]
    G -->|"out-of-fold probs"| H

    H --> I["Calibrated ensemble\nprediction"]
    I --> J["models/hybrid_ensemble_core.joblib"]

    J --> K["FastAPI /predict\napi/main.py"]
    K --> L["Streamlit dashboard\napp/streamlit_ui.py"]
    K --> M["TreeSHAP risk drivers"]
```

**Feature construction, in order:**

```mermaid
flowchart LR
    R["Raw observations"] --> S["Clinical safety-bound\noutlier clipping"]
    S --> T1["Aggregates:\nmean · max · min · std\ncount · first · last"]
    S --> T2["Missingness flags\n(never measured?)"]
    S --> T3["0-6h vs last-6h\ntrajectory deltas"]
    T1 --> U["Derived clinical scores\nShock Index · P/F Ratio\nBUN/Creat · GCS trend\nInstability score"]
    T1 --> V["Tabular feature matrix"]
    T2 --> V
    T3 --> V
    U --> V
```

## Feature Engineering

Implemented in [`src/features.py`](src/features.py):

| Category | Description |
|---|---|
| **Outlier clipping** | Physiologically impossible readings (sensor errors, transcription typos) are nulled out per-parameter using clinical safety bounds *before* aggregation. |
| **Per-parameter aggregates** | Mean, max, min, std, observation count, first, and last value over the 48h window — the most recent reading before the cutoff is often the single strongest signal in ICU early-warning scores (NEWS/MEWS). |
| **Informative missingness** | Whether a parameter was *ever* measured is itself predictive (e.g. a never-drawn troponin), encoded explicitly per parameter. |
| **Trajectory deltas** | First-6h vs last-6h mean, capturing whether a patient is stabilizing or deteriorating — not just their static level. |
| **Derived clinical scores** | Shock Index, Rate-Pressure Product, P/F Ratio (lung function), BUN/Creatinine ratio, GCS deterioration severity, and a composite physiological instability score. |
| **Missing-value handling** | Aggregate columns are left as `NaN` (never zero-filled) when a parameter was never measured — LightGBM's native missing-value split-finding learns from this directly, instead of a fabricated zero being mistaken for a real reading (e.g. "Platelets = 0"). |

## Project Structure

```
ICU Project/
├── api/
│   └── main.py                 # FastAPI inference service (/predict, /health)
├── app/
│   └── streamlit_ui.py         # Clinician-facing risk-scoring dashboard
├── src/
│   ├── data_pipeline.py        # Raw text parsing + parquet caching
│   ├── features.py             # Tabular + sequence feature engineering
│   ├── model_dl.py             # Bidirectional LSTM (PyTorch)
│   ├── evaluate.py             # CV loop, metrics, stacking ensemble
│   ├── explain.py              # TreeSHAP explanation helpers
│   ├── train.py                # Single-cohort (Set A) training entry point
│   ├── train_combined.py       # Combined-cohort (Set A+B) training entry point
│   ├── tune_lgbm.py            # Randomized LightGBM hyperparameter search
│   ├── test_set_b.py           # Prospective evaluation on Set B
│   ├── test_set_c.py           # Standalone evaluation on unseen Set C
│   └── utils.py                # Logging, seeding, artifact I/O
├── data/
│   ├── raw/{set-a,set-b,set-c}/   # Unzipped PhysioNet Challenge 2012 files
│   └── processed/                # Parquet caches, audit CSVs, tuning results
├── models/
│   └── hybrid_ensemble_core.joblib   # Serialized fold models + stacker + LSTM
├── logs/
│   └── Pipeline_execution.log  # Full run history, every training/serving event
├── config.py                   # Paths, clinical bounds, hyperparameters
└── requirements.txt
```

## API Schema

**`POST /predict`**

<table>
<tr><th>Request</th><th>Response</th></tr>
<tr valign="top"><td>

```json
{
  "Age": 72,
  "Gender": 1,
  "Observations": [
    {"Parameter": "HR", "Value": 118},
    {"Parameter": "GCS", "Value": 8},
    {"Parameter": "SysABP", "Value": 82},
    {"Parameter": "Temp", "Value": 38.9},
    {"Parameter": "Lactate", "Value": 4.1}
  ]
}
```

</td><td>

```json
{
  "Mortality_Risk_Probability": 0.6546,
  "Clinical_Status_Flag": "CRITICAL HIGH RISK",
  "Primary_Risk_Drivers": {
    "escalating": [
      {"feature": "Glasgow Coma Scale (Gcs) Last", "impact": 1.227},
      {"feature": "Core Body Temperature Mean", "impact": 0.675}
    ],
    "mitigating": [
      {"feature": "Serum Bicarbonate (Hco3) Last", "impact": -0.231}
    ]
  }
}
```

</td></tr>
</table>

Submitted vitals are mapped onto the model's full ~340-feature space (derived clinical ratios are
recomputed live), and anything not submitted is treated as genuinely missing — the same
`NaN`-aware representation used during training — rather than a misleading default.

## Tech Stack

| Layer | Tools |
|---|---|
| Data & Features | ![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white) |
| Modeling | ![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white) |
| Explainability | ![SHAP](https://img.shields.io/badge/SHAP-8A2BE2?style=flat) |
| Serving | ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white) ![Uvicorn](https://img.shields.io/badge/Uvicorn-2E3440?style=flat) |
| Dashboard | ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat&logo=plotly&logoColor=white) |

## Getting Started

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place unzipped PhysioNet Challenge 2012 files (+ matching Outcomes-*.txt) under:
#    data/raw/set-a/, data/raw/set-b/, data/raw/set-c/

# 3. (Optional) re-tune LightGBM hyperparameters
python -m src.tune_lgbm

# 4. Train — combined Set A+B cohort (recommended) or Set A only
python -m src.train_combined
python -m src.train

# 5. Serve
uvicorn api.main:app --port 8000
streamlit run app/streamlit_ui.py

# 6. Evaluate on the fully independent, never-trained-on Set C cohort
python -m src.test_set_c
```

## Reproducibility Notes

- `config.SEED` fixes Python, NumPy, and PyTorch's global RNGs (`src/utils.py`), and every
  `train_test_split` / `StratifiedKFold` call is seeded explicitly.
- **LightGBM is exactly reproducible** run-to-run given the same data and config.
- **The LSTM is not bit-exact**, even with all seeds fixed — CPU multi-threaded linear algebra
  does not guarantee identical floating-point summation order between process runs. Expect the
  final holdout AUPRC to land within a `~0.53–0.55` band rather than at one fixed decimal;
  LightGBM's cross-validated score is the fully stable reference number to cite.
- Sequence tensors for the LSTM are normalized using **training-split statistics only**, and are
  re-applied identically at holdout/serving time to avoid any test-set leakage.

---

<div align="center">

*Built on the PhysioNet/CinC Challenge 2012 dataset. For research and educational use.*

</div>
