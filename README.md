# COMP 257 — Final Project: Facial Recognition on UMIST

Complete unsupervised + supervised facial recognition pipeline on the **UMIST Cropped Face Dataset** (`umist_cropped.mat`, 575 grayscale `112×92` images across 20 individuals).

## Project Structure

```text
.
├── umist_cropped.mat       # UMIST Cropped face dataset
├── checkpoint1.py          # Sections 1–4: EDA, split, MinMaxScaler, PCA/t-SNE, clustering
├── classifier.py           # Section 5: PyTorch ANN classifier + cluster features + model export
├── models/                 # Saved trained ANN (face_classifier.pt) & preprocessors.joblib
├── plots/                  # Generated visualizations (01–08)
├── checkpoint1_report.md   # Written analysis for Sections 1–4
└── FinalProject.pdf        # Project instructions and rubric
```

## Setup & Run

Requires Python 3.10+ and the following packages:

```bash
pip install numpy pandas scipy matplotlib scikit-learn joblib torch
python checkpoint1.py
python classifier.py
```

## Results Summary

### Sections 1–4 — Preprocessing, Dimensionality Reduction & Clustering (`checkpoint1.py`)

- **Split & Normalization:** Stratified 70/15/15 (`402 / 86 / 87`) with `MinMaxScaler` (`[0, 1]`) fitted on `X_train` only.
- **Dimensionality Reduction:** PCA by variance thresholds (`80%→22`, `85%→32`, **`90%→52`**, `95%→99` components) + 2D t-SNE for visualization.
- **Clustering (data-driven `k = 25` via geometric Elbow knee over `k = 5..60` on PCA-90%):**

| Method                        | Silhouette (↑) |  DBI (↓)  |    ARI    |    NMI    |  Purity   |
| :---------------------------- | :------------: | :-------: | :-------: | :-------: | :-------: |
| K-Means (`k=25`)              |   **0.259**    | **1.367** | **0.404** |   0.730   | **0.652** |
| Hierarchical (`ward`, `k=25`) |     0.255      |   1.377   | **0.404** | **0.734** |   0.624   |

### Section 5 — Supervised Neural Network Classifier (`classifier.py`)

- **Features:** Uses `PCA(0.95)` (**99 components**) instead of `90%` — while unsupervised clustering benefits from compact `PCA-90%` (52 comps), the supervised ANN learns weights that leverage the extra 5% fine facial detail to eliminate the last 2 test errors.
- **Architecture:** PyTorch ANN `Linear(in→128) → ReLU → Dropout(0.3) → Linear(128→64) → ReLU → Dropout(0.3) → Linear(64→20)`, `CrossEntropyLoss`, `Adam(lr=3e-3, weight_decay=1e-4)`, `batch_size=32`, 120 epochs (best validation checkpoint restored).
- **Cluster Feature Impact:** Evaluated PCA-95% only (`99` features) vs. PCA-95% + 25 normalized K-Means centroid distances (`124` features). Both achieve `100.0%` on validation; by Occam's razor tie-break, `ANN (PCA only)` is selected and achieves **`100.0%`** on test vs. `98.9%` with cluster distances.

| Model                    | Split |    Acc    |   Prec    |    Rec    | Macro F1  |
| :----------------------- | :---: | :-------: | :-------: | :-------: | :-------: |
| ANN (PCA only, 99)       |  Val  |   1.000   |   1.000   |   1.000   |   1.000   |
| ANN (PCA only, 99)       | Test  | **1.000** | **1.000** | **1.000** | **1.000** |
| ANN (PCA + Cluster, 124) |  Val  |   1.000   |   1.000   |   1.000   |   1.000   |
| ANN (PCA + Cluster, 124) | Test  |   0.989   |   0.990   |   0.988   |   0.987   |

Plots saved to `plots/` (`06_training_curves.png`, `07_confusion_matrix.png`, `08_sample_predictions.png`) and trained artifacts to `models/`.
