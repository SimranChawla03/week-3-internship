"""
Week 3 Practice 2: Visualize K-Means Clusters with Matplotlib
-----------------------------------------------------------
Covers:
- Practice Question 2: Visualize clusters with matplotlib.
- Assignment 1: Perform K-Means on Iris dataset and visualize clusters.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def main() -> None:
    """Cluster the Iris dataset with K-Means and save cluster scatter plots."""
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "iris.csv"
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "kmeans_iris_clusters.png"

    # 1. Load dataset and select the 4 numerical measurements
    df = pd.read_csv(data_path)
    feature_cols = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]
    X = df[feature_cols]

    # 2. Scale features and fit K-Means (k=3)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    centers_cm = scaler.inverse_transform(kmeans.cluster_centers_)

    # 3. Plot two feature pairs side by side using Matplotlib
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel: Petal Length vs Petal Width (indices 2 and 3)
    for cluster_id in range(3):
        mask = clusters == cluster_id
        axes[0].scatter(
            df.loc[mask, "petal length (cm)"],
            df.loc[mask, "petal width (cm)"],
            color=colors[cluster_id],
            label=f"Cluster {cluster_id}",
            alpha=0.8,
            edgecolors="k",
            s=60,
        )
    axes[0].scatter(
        centers_cm[:, 2],
        centers_cm[:, 3],
        color="red",
        marker="*",
        s=260,
        edgecolors="black",
        label="Centroids",
        zorder=5,
    )
    axes[0].set_title("K-Means Clusters (Petal Features)")
    axes[0].set_xlabel("Petal Length (cm)")
    axes[0].set_ylabel("Petal Width (cm)")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Right panel: Sepal Length vs Sepal Width (indices 0 and 1)
    for cluster_id in range(3):
        mask = clusters == cluster_id
        axes[1].scatter(
            df.loc[mask, "sepal length (cm)"],
            df.loc[mask, "sepal width (cm)"],
            color=colors[cluster_id],
            label=f"Cluster {cluster_id}",
            alpha=0.8,
            edgecolors="k",
            s=60,
        )
    axes[1].scatter(
        centers_cm[:, 0],
        centers_cm[:, 1],
        color="red",
        marker="*",
        s=260,
        edgecolors="black",
        label="Centroids",
        zorder=5,
    )
    axes[1].set_title("K-Means Clusters (Sepal Features)")
    axes[1].set_xlabel("Sepal Length (cm)")
    axes[1].set_ylabel("Sepal Width (cm)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("K-Means Clustering (k=3) on the Iris Dataset", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"Cluster visualization saved successfully to: {plot_path}")


if __name__ == "__main__":
    main()
