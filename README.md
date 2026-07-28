# Robust ML for ALICE Dₛ Meson Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](notebooks/alice-ds-meson-robustness.ipynb)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DatAmin-labs/alice-ds-meson-ml-robustness/blob/main/notebooks/alice-ds-meson-robustness.ipynb)
[![Smoke test](https://github.com/DatAmin-labs/alice-ds-meson-ml-robustness/actions/workflows/smoke-test.yml/badge.svg)](https://github.com/DatAmin-labs/alice-ds-meson-ml-robustness/actions/workflows/smoke-test.yml)
[![License: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)

An MSc Big Data dissertation investigating whether strong classifier performance survives realistic input degradation. Seven machine-learning and deep-learning models are benchmarked on ALICE Monte Carlo data for binary prompt vs non-prompt Dₛ meson classification, then stress-tested with Gaussian feature smearing that simulates detector-resolution effects.

> **Core result:** the MLP achieved the best clean-data Macro-F1 (0.7760), but Random Forest was the most robust under severe smearing, retaining 0.6090 Macro-F1 at σ = 50% versus 0.4764 for the MLP. This highlights why deployment decisions should consider robustness alongside headline accuracy.

![Macro-F1 under progressive feature smearing](assets/robustness-under-smearing.png)

## Why this project matters

Machine-learning systems often look strongest on clean test data and fail after deployment when measurement conditions shift. Particle-physics classification makes this problem concrete: detector resolution perturbs reconstructed features, while the model must continue producing scientifically reliable predictions. This study evaluates both predictive quality and stability under controlled distribution shift.

The project demonstrates skills directly relevant to data science and ML roles:

- end-to-end analysis of 261,665 labelled observations and 40 engineered features;
- imbalanced binary classification with leakage-safe preprocessing and stratified evaluation;
- benchmarking across linear, ensemble, gradient-boosting, and neural architectures;
- robustness testing under global and feature-group distribution shifts;
- interpretability with model feature importance and SHAP;
- evidence-based model selection balancing accuracy, reliability, explainability, and compute cost.

## Results at a glance

| Model | Accuracy | ROC AUC | Macro-F1 | Macro-F1 at σ = 50% |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8086 | 0.8705 | 0.7379 | 0.4913 |
| **Random Forest** | 0.8220 | 0.8916 | 0.7705 | **0.6090** |
| XGBoost | 0.8204 | 0.8920 | 0.7696 | 0.5840 |
| CatBoost | **0.8227** | **0.8937** | 0.7718 | 0.5551 |
| LightGBM | 0.8223 | 0.8929 | 0.7729 | 0.5612 |
| MLP | 0.8219 | 0.8925 | **0.7760** | 0.4764 |
| 1D CNN | 0.8008 | 0.8729 | 0.7337 | 0.4514 |

![Baseline model comparison](assets/model-comparison.png)

Key findings:

1. **Best clean-data scores do not imply best robustness.** CatBoost led accuracy and ROC AUC, while the MLP led Macro-F1; Random Forest degraded least under progressively stronger noise.
2. **Topological precision is the critical dependency.** Smearing decay-length, pointing-angle, and impact-parameter features produced the largest performance losses.
3. **Tree ensembles offer the strongest operational trade-off.** They approached neural-network performance with better robustness, clearer interpretation, and substantially lower training cost.
4. **A 1D CNN is poorly matched to this tabular problem.** It was slower, overfit more strongly, and underperformed the simpler MLP and tree-based approaches.

## Experimental design

```text
ALICE Monte Carlo data
        ↓
Label engineering and 40-feature selection
        ↓
Stratified 80/20 split and leakage-safe scaling
        ↓
7-model benchmark on clean held-out data
        ↓
Global smearing (σ = 0% ... 50%)
and group-wise smearing (kinematic / topological / PID)
        ↓
Accuracy, ROC AUC, Macro-F1, SHAP, and feature-importance analysis
```

![Sensitivity to feature-group smearing](assets/feature-group-sensitivity.png)

## Repository structure

```text
.
├── assets/                 # Selected portfolio-ready result figures
├── notebooks/
│   └── alice-ds-meson-robustness.ipynb
├── scripts/                # Data download and fast validation commands
├── src/alice_robustness/   # Reusable loading, smearing, and evaluation code
├── reports/
│   └── msc-dissertation.pdf
├── CITATION.cff
├── LICENSE                 # MIT license for source code
├── NOTICE                   # Separate dissertation copyright notice
└── requirements.txt
```

## Reproduce the analysis

Python 3.10 or later is recommended. The notebook contains the data-download commands and the complete workflow.

```bash
git clone https://github.com/DatAmin-labs/alice-ds-meson-ml-robustness.git
cd alice-ds-meson-ml-robustness
python -m venv .venv
```

Activate the environment, then run:

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
jupyter lab notebooks/alice-ds-meson-robustness.ipynb
```

Use `requirements-lock.txt` instead when exact top-level package versions are required for a reproducible environment.

The source datasets are downloaded from CERNBox and are intentionally excluded from version control because of their size. The downloader is cross-platform and safely reuses existing files.

### Five-minute validation

The smoke test uses a small synthetic dataset to verify the reusable smearing, evaluation, and Random Forest workflow without downloading the CERN data or training the neural networks.

```bash
python -m pip install -r requirements-smoke.txt
python scripts/smoke_test.py
```

GitHub Actions runs this same check on every push and pull request.

### Runtime expectations

| Workflow | Typical requirement |
|---|---|
| Smoke test | Under 1 minute after installation; less than 1 GB RAM |
| Data download | Several hundred MB; duration depends on CERNBox and network speed |
| Full CPU notebook | Approximately 45-75 minutes; 16 GB RAM recommended |
| Full GPU notebook | Approximately 15-35 minutes; CUDA-compatible PyTorch recommended |

Actual times vary by hardware. The saved notebook outputs and figures allow reviewers to inspect the full results without retraining every model.

## Interpretability

Feature attribution was evaluated using native tree importance, logistic-regression coefficients, and SHAP values. The models learned physically meaningful signals dominated by decay topology; when those measurements were smeared, particle-identification variables gained relative importance.

![XGBoost SHAP feature importance](assets/shap-feature-importance.png)

## Limitations and next steps

- Gaussian smearing is a controlled proxy for detector effects, not a full detector-response simulation.
- Hyperparameter optimisation was deliberately limited to keep the seven-model comparison tractable.
- Future work could add noise-aware training, calibration analysis, repeated cross-validation, uncertainty estimates, and evaluation on real collision data.
- The 1D CNN assumes locality in an ordered feature vector, which is not naturally guaranteed for heterogeneous tabular variables.

## Author and academic context

**Amin Mohammed Adahman**  
MSc Big Data, University of Derby, 2025-2026

The full dissertation is available at [reports/msc-dissertation.pdf](reports/msc-dissertation.pdf). If this work supports your research, please use the citation metadata in [CITATION.cff](CITATION.cff).

## Licence

The source code is released under the [MIT License](LICENSE). The dissertation document and its written content remain copyright of the author; see [NOTICE](NOTICE).
