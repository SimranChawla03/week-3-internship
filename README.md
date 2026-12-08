# Week 3 – AI & Machine Learning Internship: Unsupervised Learning, Dimensionality Reduction & Model Persistence

This repository contains the complete, verified Week 3 internship submissions, practice exercises, study materials, and the **Iris Flower Clustering** mini-project.

---

## 1. Week 3 Overview & Objectives

- **Weekly Theme:** Unsupervised Learning + Model Evaluation
- **Core Focus Areas:** Clustering, Dimensionality Reduction, Feature Scaling, and Model Persistence
- **Topics Covered:**
  - Feature scaling (`StandardScaler`) for distance-based and variance-based algorithms
  - **K-Means Clustering** and interpreting cluster centroids
  - **Elbow Method** (Within-Cluster Sum of Squares / Inertia) & Silhouette Score for choosing optimal `K`
  - **PCA (Principal Component Analysis)** for dimensionality reduction (4D → 2D and 13D → 2D)
  - **Explained Variance Ratio** and cumulative variance scree analysis
  - **Model Saving & Loading** with `joblib` and `pickle`
- **Technologies Used:** Python 3, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Joblib, Jupyter (`nbconvert`)

---

## 2. Repository Structure

```text
Week-3-ML-Internship/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notes/
│   ├── Week_3_Overview.pdf
│   └── Practice_Set.pdf
│
├── practice/
│   ├── data/
│   │   ├── iris.csv
│   │   └── wine.csv
│   ├── outputs/
│   │   ├── elbow_method_k.png
│   │   ├── kmeans_iris_clusters.png
│   │   ├── kmeans_iris_model.joblib
│   │   ├── pca_2d_projection.png
│   │   ├── pca_explained_variance.png
│   │   └── scaler_and_pca.pkl
│   ├── kmeans_iris.py
│   ├── visualize_clusters.py
│   ├── elbow_method.py
│   ├── pca_dimensionality_reduction.py
│   ├── explained_variance_ratio.py
│   └── model_save_load.py
│
└── mini_project/
    └── iris_flower_clustering/
        ├── README.md
        ├── iris_clustering.ipynb
        ├── data/
        │   └── iris.csv
        └── outputs/
            ├── clusters_vs_true_labels.png
            ├── elbow_plot.png
            ├── feature_pairplot.png
            ├── iris_clustered.csv
            └── iris_kmeans_model.joblib
```

---

## 3. Practical Assignments & Verified Results

| Practice Script | Requirement Covered | Key Verified Output |
| :--- | :--- | :--- |
| [`practice/kmeans_iris.py`](practice/kmeans_iris.py) | Apply K-Means (`k=3`) on scaled Iris dataset and print cluster centers | Cluster sizes: `53`, `50`, `47`; Model Inertia (WCSS): `139.8205`; centroids printed in standardized & `cm` scales |
| [`practice/visualize_clusters.py`](practice/visualize_clusters.py) | Visualize K-Means clusters & centroids with Matplotlib | Saves 2-panel Petal & Sepal scatter plots ([`kmeans_iris_clusters.png`](practice/outputs/kmeans_iris_clusters.png)) |
| [`practice/elbow_method.py`](practice/elbow_method.py) | Elbow Method (`K=1..10`) for choosing optimal `K` | WCSS drops `600.00 -> 222.36 -> 139.82` at `K=3`, then flattens; Silhouette Score (`K=3`): `0.4599` ([`elbow_method_k.png`](practice/outputs/elbow_method_k.png)) |
| [`practice/pca_dimensionality_reduction.py`](practice/pca_dimensionality_reduction.py) | Apply PCA to reduce datasets to 2D | Iris `(150, 4) -> (150, 2)` keeping **95.81%** variance; Wine `(178, 13) -> (178, 2)` keeping **55.41%** variance ([`pca_2d_projection.png`](practice/outputs/pca_2d_projection.png)) |
| [`practice/explained_variance_ratio.py`](practice/explained_variance_ratio.py) | Compute PCA explained variance ratio | Iris: `PC1=0.7296`, `PC2=0.2285` (`95.81%` cum.); Wine top 2: `0.3620`, `0.1921`, 10 components reach `96.17%` ([`pca_explained_variance.png`](practice/outputs/pca_explained_variance.png)) |
| [`practice/model_save_load.py`](practice/model_save_load.py) | Save and load trained models using `joblib` & `pickle` | Reloaded models produce identical predictions `[1, 0, 2]` and matching 2D PCA coordinates |

---

## 4. Mini Project 3: Iris Flower Clustering Project

Located in [`mini_project/iris_flower_clustering/`](mini_project/iris_flower_clustering/README.md) with the fully executed notebook [`iris_clustering.ipynb`](mini_project/iris_flower_clustering/iris_clustering.ipynb).

### Dataset Information
- **Source:** [Iris Species Dataset (UCI / Kaggle)](https://www.kaggle.com/datasets/uciml/iris)
- **File:** [`mini_project/iris_flower_clustering/data/iris.csv`](mini_project/iris_flower_clustering/data/iris.csv) (`150` rows × `6` columns: `Id`, `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`, `Species`, zero missing values)
- **Data Integrity:** The raw CSV remains untouched; cluster predictions and PCA projections are exported separately to [`outputs/iris_clustered.csv`](mini_project/iris_flower_clustering/outputs/iris_clustered.csv).

### Key Findings (Predicted Clusters vs. True Labels)
- **K-Means (`k=3`) Metrics:** Inertia (WCSS) = `139.8205`, Silhouette Score = `0.4599`.
- **2D PCA Projection Variance Retained:** `PC1 = 72.96%`, `PC2 = 22.85%` (Total: **95.81%**).
- **Contingency Table & Alignment:**
  - `Cluster 1` captures **50 / 50 (`100%`)** of `Iris-setosa`.
  - `Cluster 0` captures **39** `Iris-versicolor` and **14** `Iris-virginica`.
  - `Cluster 2` captures **36** `Iris-virginica` and **11** `Iris-versicolor`.
  - **Aligned Clustering Accuracy:** `83.33%` | **Adjusted Rand Index (ARI):** `0.6201` | **Homogeneity Score:** `0.6591`

---

## 5. Setup & How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Practice Scripts
```bash
cd practice
python kmeans_iris.py
python visualize_clusters.py
python elbow_method.py
python pca_dimensionality_reduction.py
python explained_variance_ratio.py
python model_save_load.py
```

### 3. Execute the Mini-Project Notebook
```bash
cd mini_project/iris_flower_clustering
jupyter nbconvert --to notebook --execute --inplace iris_clustering.ipynb
```

---

## 6. Key Learnings
- Always standardize numerical features (`StandardScaler`) before K-Means or PCA so features with larger ranges (e.g., `proline` in the Wine dataset or `SepalLengthCm` vs `PetalWidthCm` in Iris) do not dominate distance or variance calculations.
- The **Elbow Method** and **Silhouette Score** work best together when selecting `K` without relying on ground-truth labels.
- **PCA** compresses correlated features into orthogonal components, letting us visualize 4D flower data in 2D while retaining **95.81%** of total variance.
- Persisting complete preprocessing + model pipelines with `joblib` or `pickle` prevents train/inference preprocessing mismatches when loading models for reuse.
