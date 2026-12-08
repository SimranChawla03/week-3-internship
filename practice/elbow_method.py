"""
Week 3 Practice 3: Elbow Method for Choosing Optimal K
------------------------------------------------------
Covers:
- Week 3 Overview Topic: Elbow method for choosing K.
- Also prints Silhouette Score (for k >= 2) to help confirm cluster quality.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def main() -> None:
    """Evaluate K=1..10 using WCSS (Elbow Method) and Silhouette Score on Iris."""
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "iris.csv"
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "elbow_method_k.png"

    df = pd.read_csv(data_path)
    feature_cols = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]
    X_scaled = StandardScaler().fit_transform(df[feature_cols])

    k_values = list(range(1, 11))
    wcss_values = []
    silhouette_values = []

    print(f"{'K':>3} | {'WCSS (Inertia)':>15} | {'Silhouette Score':>17}")
    print("-" * 42)

    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        wcss = kmeans.inertia_
        wcss_values.append(wcss)

        if k >= 2:
            sil = silhouette_score(X_scaled, labels)
            silhouette_values.append(sil)
            print(f"{k:>3} | {wcss:>15.4f} | {sil:>17.4f}")
        else:
            print(f"{k:>3} | {wcss:>15.4f} | {'N/A (needs k>=2)':>17}")

    # Plot Elbow Curve and Silhouette Scores side by side
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(k_values, wcss_values, marker="o", linewidth=2, color="#1f77b4")
    axes[0].axvline(x=3, color="red", linestyle="--", label="Elbow at K = 3")
    axes[0].set_title("Elbow Method (WCSS vs Number of Clusters K)")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("WCSS (Inertia)")
    axes[0].set_xticks(k_values)
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(k_values[1:], silhouette_values, marker="s", linewidth=2, color="#2ca02c")
    axes[1].axvline(x=3, color="red", linestyle="--", label="Expected K = 3")
    axes[1].set_title("Silhouette Score vs Number of Clusters K")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(k_values[1:])
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Choosing Optimal K on the Iris Dataset", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"\nElbow method plot saved to: {plot_path}")
    print("Observation: WCSS drops sharply up to K=3, then flattens out (the 'elbow').")


if __name__ == "__main__":
    main()
