# Interpretable MCI Progression Prediction

Master's thesis project on predicting the progression of **Mild Cognitive Impairment (MCI) to Alzheimer's Disease** using interpretable machine learning. The goal is not only to classify patients as progressive (pMCI) or stable (sMCI), but to understand *which brain regions* drive predictions and whether distinct **disease subtypes** can be identified.

---

## Research Questions

- Can machine learning reliably distinguish pMCI from sMCI patients using structural MRI features?
- Which brain regions are most predictive of MCI progression?
- Do SHAP-based explanations reveal clinically meaningful patient subtypes?
- How do interpretability methods (SHAP, LIME, PCA) compare in their feature importance rankings?
- Do findings generalize across different dataset configurations?

---

## Methods

### Classification
Seven models are evaluated across 100 randomized train/test splits for robust comparison:
Naive Bayes, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, MLP, SVM.

The best model (highest median test AUC) is selected for downstream interpretation.

### Interpretability
| Method | Purpose |
|--------|---------|
| **SHAP** | Per-instance feature contributions (TreeExplainer / Permutation Explainer) |
| **LIME** | Local and global surrogate model explanations |
| **PCA** | Comparison of variance-based vs. prediction-based feature importance |

### Subtype Discovery
Gaussian Mixture Model (GMM) clustering on SHAP values of pMCI patients — BIC-based model selection to find optimal cluster count and identify heterogeneous progression patterns.

---

## Data

**ADNI (Alzheimer's Disease Neuroimaging Initiative)** — structural MRI brain volumetrics.

> **Note:** The `data/` directory is excluded from this repository. ADNI data is restricted by a data use agreement and cannot be publicly distributed. Access can be requested at [adni.loni.usc.edu](https://adni.loni.usc.edu).

**Features (58 total):**
- 29 z-score normalized baseline brain volumes (hippocampus, gray matter regions, ventricles, cerebellum, etc.)
- 29 gradient features (volumetric change rates between sessions)

**Dataset configurations:**
- `bound_with-mci-qc` — strictest quality control (primary)
- `unbound_with-mci-qc` — relaxed filtering
- `bound` — no QC filter

---

## Project Structure

```
Master_Thesis/
├── src/
│   ├── pipeline.py              # Main entry point
│   ├── utils.py                 # Data loading & training helpers
│   ├── parameter_optimizer.py   # Hyperparameter tuning
│   ├── shap_analysis.py         # SHAP analysis module
│   ├── global_lime.py           # LIME analysis module
│   ├── clustering.py            # GMM clustering module
│   ├── pca.py                   # PCA analysis module
│   ├── plotting.py              # Visualization functions
│   └── analysis.ipynb           # Summary analysis notebook
│
├── models/                      # Optimized model parameters (JSON)
├── results/                     # Output metrics and pickled results
├── plots/                       # Generated visualizations
├── data/                        # ADNI data (excluded from git)
└── literature/                  # Reference notes and abbreviations
```

---

## Usage

### Requirements

```bash
pip install scikit-learn numpy pandas matplotlib seaborn shap lime scipy tqdm nilearn
```

Python 3.8+ required.

### Run the full pipeline

```bash
python src/pipeline.py --data-dir data/SaVAD_data/bound_with-mci-qc
```

**Options:**

| Flag | Description |
|------|-------------|
| `--data-dir` | Path to dataset directory |
| `--results-dir` | Output directory for results (default: `results/`) |
| `--plots-dir` | Output directory for plots (default: `plots/`) |
| `--no-gradients` | Use only 29 baseline features (no gradient features) |
| `--max-splits` | Limit number of splits processed (useful for testing) |
| `--quiet` | Suppress progress output |

### Interactive analysis

```bash
jupyter notebook src/analysis.ipynb
```

### Hyperparameter optimization

```bash
python src/parameter_optimizer.py --data-dir data/SaVAD_data/bound_with-mci-qc
```

---

## Outputs

| File | Description |
|------|-------------|
| `results/all_model_metrics.csv` | AUC, accuracy, and train/test performance per model per split |
| `results/all_shap_results.pkl` | SHAP values, predictions, voting results |
| `results/all_clustering_results.pkl` | GMM cluster assignments |
| `results/all_global_lime.pkl` | LIME coefficients and quality metrics |
| `results/all_pca_results.pkl` | PCA loadings and comparisons |
| `plots/` | ~2700 PDFs (per-split SHAP, LIME, clustering, PCA plots) |

---

## Key Design Decisions

- **100 random splits**: Provides robust model evaluation and stable SHAP aggregation
- **RobustScaler**: Handles outliers in brain volumes
- **Global best model**: One model (best median test AUC across all splits) used for all interpretation to ensure consistency
- **TreeExplainer for tree models**: Faster and exact; Permutation Explainer for linear/neural models
- **Clustering on SHAP values**: Focuses on pMCI patients to identify progression subtypes, not just model clusters
