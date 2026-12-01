# COMP 257 — Final Project: Checkpoint #1 Report
**Clustering and Feature Analysis on the UMIST Cropped Face Dataset**

---

## 1. Data Preparation [2 pts]
- **Source:** `umist_cropped.mat` contains two MATLAB arrays: `facedat` (20 image stacks) and `dirnames` (20 person IDs: `1a` through `1t`).
- **Structure:** **575 grayscale images** of size **112 × 92** (10,304 pixel features per image, `uint8` values in `[1, 239]`, mean `89.4`), distributed unevenly across 20 individuals (between 19 and 48 images per person, mean `28.75`).
- **Data Quality & Insights:** Zero missing values (`NaN = 0`) and zero constant pixels, with **10 exact duplicate images** flagged for awareness prior to final modeling. Mean brightness varies nearly 2× across individuals (`66.2` for `1t` to `128.3` for `1a`), and each subject rotates continuously from profile to frontal pose — directly motivating normalization and dimensionality reduction.
- **Formatting:** Each image was flattened into a 10,304-feature row and stored in a Pandas `DataFrame` with a `label` column matching its person ID.

![Sample Faces](plots/01_sample_faces.png)

![Dataset & Preprocessing Insights](plots/01b_dataset_insights.png)

---

## 2. Data Splitting & Normalization [5 pts]
- **Split Ratio:** **70% Train (402) / 15% Validation (86) / 15% Test (87)** using **stratified sampling** (`train_test_split(..., stratify=y)`).
- **Why 70/15/15 + Stratification:** Because class sizes range from 19 to 48 images, random splitting risks leaving small classes under-represented in validation or test sets. Stratification preserves exact class proportions across all three subsets (even the smallest classes of 19 images retain 13 train / 3 val / 3 test samples), ensuring fair model evaluation.
- **Normalization (No Leakage):** `MinMaxScaler` was fitted **only on `X_train`** (scaling pixels to `[0, 1]`) and then used to transform `X_train`, `X_val`, and `X_test`.

![Split Distribution](plots/02_split_distribution.png)

---

## 3. Dimensionality Reduction [8 pts]
Each image has **10,304 dimensions**, making raw-pixel clustering slow and vulnerable to the curse of dimensionality. We compared two complementary techniques:

1. **PCA (Linear — Variance Thresholds):** Instead of picking arbitrary component counts, we evaluated `PCA(n_components=pct)` across variance retention targets on `X_train_s`:
   | Variance Retained | Components Needed |
   | :---: | :---: |
   | 80% | 22 |
   | 85% | 32 |
   | **90%** | **52** |
   | 95% | 99 |

   We selected **`PCA(0.90)` (52 components)** as the compact input for clustering: it cuts dimensionality by **99.5%** (10,304 → 52) while preserving **90%** of variance — avoiding the jump to 99 components required for the last 5%.

2. **t-SNE (Non-Linear):** Applied to PCA-90% (`perplexity=30`, 2D) to inspect local neighborhood structure.
   - **PCA (2D) vs. t-SNE (2D):** The first two PCA components capture global illumination and head-pose trends, leaving most identities heavily overlapped. t-SNE preserves local similarity and separates individuals into tight, distinct islands (often split into 1–2 pose arcs per person). Because t-SNE distorts global distances, we use **PCA-90% (52 components) for clustering** and **t-SNE for 2D visualization**.

![Dimensionality Reduction](plots/03_dim_reduction.png)

---

## 4. Clustering [25 pts]

### 4.1 Algorithms & Rationale
- **K-Means:** Fast, centroid-based partitioning baseline that works well on compact, Euclidean PCA features.
- **Hierarchical Clustering (Agglomerative):** Deterministic bottom-up merging without random initialization sensitivity; well-suited for face manifolds where individuals form sequential pose chains.

### 4.2 Hyperparameter Tuning (Unsupervised)
- **K-Means (`k`):** Swept `k ∈ {5, 10, …, 60}` without using labels. Because face pose rotations form continuous arcs rather than isolated spheres, the inertia curve is smooth while Silhouette increases and Davies-Bouldin decreases steadily with `k`. To select `k` objectively without label leakage, we computed the **geometric Elbow knee** (maximum perpendicular distance to the chord from `k=5` to `k=60`), which selected **`k = 25`**. Physically, `k = 25` accommodates the 20 subjects plus a few pose-split sub-clusters without over-fragmenting the dataset.
- **Hierarchical (`linkage`):** Compared `ward`, `complete`, and `average` at `k = 25`. **Ward linkage** achieved the highest Silhouette score (`0.255`) because minimizing within-cluster variance matches the continuous pose clusters in PCA space.

![Clustering Tuning](plots/04_clustering_tuning.png)

### 4.3 Challenges of High-Dimensional Image Data
In 10,304-pixel space, pairwise Euclidean distances concentrate and become dominated by background, lighting, and head angle. Reducing to **PCA-90% (52 components)** removes high-frequency noise and redundant correlated pixels, speeding up clustering and making Euclidean distances meaningful. Remaining overlap is driven by **pose variation** (left profile vs. frontal vs. right profile), where two different people facing the same direction can be closer in pixel space than two opposite profiles of the same person.

### 4.4 Results & Cluster Purity Analysis
Evaluated on `X_train_pca` (`n = 402`, data-driven `k = 25`, 52 PCA components):

| Method | Silhouette (↑) | DBI (↓) | ARI | NMI | Overall Purity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **K-Means (`k=25`)** | **0.259** | **1.367** | **0.404** | 0.730 | **0.652** |
| Hierarchical (`ward`, `k=25`) | 0.255 | 1.377 | **0.404** | **0.734** | 0.624 |

- **Comparison:** Moving from a hardcoded `k = 20` to the data-driven **`k = 25`** improved every metric (K-Means Purity jumped from `56.0%` to **`65.2%`**, Silhouette from `0.230` to `0.259`, and DBI dropped from `1.498` to `1.367`). K-Means leads slightly on Silhouette, DBI, and Purity, while Ward Hierarchical edges ahead on NMI (`0.734`).
- **Cluster Composition (K-Means, `k = 25`):**
  - **100% pure clusters:** **13 of 25 clusters** are completely pure (`C0`, `C2`, `C3`, `C4`, `C5`, `C6`, `C10`, `C14`, `C16`, `C18`, `C19`, `C21`, `C24`), plus `C13` (`1b`, 90.9%).
  - **Pose-split identities:** Individuals with wide head rotations split into clean pose-specific clusters (e.g., `1a` in `C4`, `C6`, `C18`; `1k` in `C0` and `C19`; `1e` in `C2` and `C3`).
  - **Mixed clusters (19%–37% purity):** Clusters `C8` (`1n`, 19.0%) and `C17` (`1p`, 28.6%) mix visually similar subjects sharing similar profile angles/lighting. This confirms that unsupervised pixel clustering captures pose + identity together, motivating the **supervised neural network classifier** in Section 5.

![Clustering 2D](plots/05_clustering_2d.png)
