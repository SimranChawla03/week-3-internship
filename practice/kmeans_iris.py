"""
Week 3 Practice 1: K-Means Clustering on the Iris Dataset
-------------------------------------------------------
Covers:
- Practice Question 1: Apply K-Means on Iris dataset and print cluster centers.
- Feature scaling with StandardScaler before distance-based clustering.
"""

from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def main() -> None:
    """Load the Iris dataset, apply K-Means clustering, and print cluster centers."""
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "iris.csv"

    # 1. Load the dataset (keep labels separate because K-Means is unsupervised)
    df = pd.read_csv(data_path)
    feature_cols = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]
    X = df[feature_cols]

    print(f"Dataset shape: {df.shape}")
    print(f"Features used for clustering: {feature_cols}\n")

    # 2. Scale features so every measurement contributes fairly to Euclidean distance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Train K-Means with k=3 clusters (matching the 3 Iris flower species)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    # 4. Print cluster centers in both scaled space and original centimeter units
    scaled_centers_df = pd.DataFrame(
        kmeans.cluster_centers_,
        columns=feature_cols,
        index=[f"Cluster {i}" for i in range(3)],
    )
    original_centers = scaler.inverse_transform(kmeans.cluster_centers_)
    original_centers_df = pd.DataFrame(
        original_centers,
        columns=feature_cols,
        index=[f"Cluster {i}" for i in range(3)],
    )

    print("Cluster Centers (Standardized / Z-Score Scale):")
    print(scaled_centers_df.round(4))
    print("\nCluster Centers (Original Scale in cm):")
    print(original_centers_df.round(4))

    # 5. Print cluster sizes and Within-Cluster Sum of Squares (Inertia)
    df_results = df.copy()
    df_results["predicted_cluster"] = cluster_labels
    print("\nNumber of samples in each predicted cluster:")
    print(df_results["predicted_cluster"].value_counts().sort_index())
    print(f"\nModel Inertia (WCSS): {kmeans.inertia_:.4f}")


if __name__ == "__main__":
    main()
