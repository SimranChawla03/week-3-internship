# Mini Project 3: Iris Flower Clustering Project

## Overview
Unsupervised clustering analysis of the **Iris Dataset (UCI / Kaggle)** using **K-Means (`k=3`)**, **StandardScaler**, **Elbow Method**, **PCA (2D projection)**, and **Cluster vs. True Label Comparison**.

## Dataset
- **Source**: [Iris Species Dataset (UCI / Kaggle)](https://www.kaggle.com/datasets/uciml/iris)
- **File**: `data/iris.csv` (150 rows × 6 columns: `Id`, `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`, `Species`)
- **Rule**: The raw dataset in `data/iris.csv` is kept untouched; outputs are saved separately in `outputs/`.

## Workflow in `iris_clustering.ipynb`
1. **Data Exploration**: Inspect shape, first 10 rows, data types, missing values, species counts, and summary statistics.
2. **Feature Scaling**: Standardize the 4 flower measurements (`StandardScaler`) before Euclidean distance clustering.
3. **Optimal K Selection**: Evaluate `K = 1..10` using WCSS (Elbow Method) and Silhouette Score.
4. **K-Means Clustering (`k = 3`)**: Fit K-Means and convert centroids back into centimeter units.
5. **PCA Dimensionality Reduction**: Reduce 4D features into 2 principal components (`PC1`, `PC2`) for visualization.
6. **Predicted Clusters vs. True Labels**: Compare unsupervised clusters against true Iris species visually (side-by-side scatter plots) and numerically (contingency table, aligned accuracy, Adjusted Rand Index, Homogeneity Score).
7. **Model Persistence & Export**: Save the trained `StandardScaler + KMeans` pipeline with `joblib` (`outputs/iris_kmeans_model.joblib`) and export predictions (`outputs/iris_clustered.csv`).

## How to Run
From `mini_project/iris_flower_clustering/`:
```bash
jupyter nbconvert --to notebook --execute --inplace iris_clustering.ipynb
```
Or open `iris_clustering.ipynb` in Jupyter / VS Code and run all cells.
