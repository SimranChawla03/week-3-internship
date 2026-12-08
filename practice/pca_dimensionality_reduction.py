"""
Week 3 Practice 4: Dimensionality Reduction with PCA (2D Projection)
--------------------------------------------------------------------
Covers:
- Practice Question 3: Apply PCA to reduce dataset to 2D.
- Assignment 2: Apply PCA to reduce dataset dimensions (demonstrated on both Iris 4D->2D and Wine 13D->2D).
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def reduce_to_2d(features_df: pd.DataFrame) -> tuple[pd.DataFrame, PCA]:
    """Scale features and project them onto the first 2 principal components."""
    X_scaled = StandardScaler().fit_transform(features_df)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    return pca_df, pca


def main() -> None:
    """Apply 2D PCA to Iris and Wine datasets and save a 2-panel visualization."""
    base_dir = Path(__file__).resolve().parent
    iris_path = base_dir / "data" / "iris.csv"
    wine_path = base_dir / "data" / "wine.csv"
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "pca_2d_projection.png"

    # 1. Iris Dataset (4 features -> 2 Principal Components)
    iris_df = pd.read_csv(iris_path)
    iris_features = iris_df.drop(columns=["target", "species"])
    iris_pca_df, iris_pca = reduce_to_2d(iris_features)
    iris_pca_df["species"] = iris_df["species"]

    print(f"Iris original shape : {iris_features.shape}")
    print(f"Iris reduced shape  : {iris_pca_df[['PC1', 'PC2']].shape}")
    print(
        f"Iris 2D variance kept: {iris_pca.explained_variance_ratio_.sum() * 100:.2f}%\n"
    )

    # 2. Wine Dataset (13 features -> 2 Principal Components)
    wine_df = pd.read_csv(wine_path)
    wine_features = wine_df.drop(columns=["target"])
    wine_pca_df, wine_pca = reduce_to_2d(wine_features)
    wine_pca_df["target"] = wine_df["target"]

    print(f"Wine original shape : {wine_features.shape}")
    print(f"Wine reduced shape  : {wine_pca_df[['PC1', 'PC2']].shape}")
    print(
        f"Wine 2D variance kept: {wine_pca.explained_variance_ratio_.sum() * 100:.2f}%\n"
    )

    # 3. Visualize both 2D projections
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for idx, species_name in enumerate(sorted(iris_pca_df["species"].unique())):
        subset = iris_pca_df[iris_pca_df["species"] == species_name]
        axes[0].scatter(
            subset["PC1"],
            subset["PC2"],
            color=colors[idx],
            label=species_name,
            alpha=0.85,
            edgecolors="k",
            s=55,
        )
    axes[0].set_title(
        f"Iris 2D PCA ({iris_pca.explained_variance_ratio_.sum() * 100:.1f}% variance)"
    )
    axes[0].set_xlabel(f"PC1 ({iris_pca.explained_variance_ratio_[0] * 100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({iris_pca.explained_variance_ratio_[1] * 100:.1f}%)")
    axes[0].legend(loc="best")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    for idx, class_id in enumerate(sorted(wine_pca_df["target"].unique())):
        subset = wine_pca_df[wine_pca_df["target"] == class_id]
        axes[1].scatter(
            subset["PC1"],
            subset["PC2"],
            color=colors[idx],
            label=f"Wine Class {class_id}",
            alpha=0.85,
            edgecolors="k",
            s=55,
        )
    axes[1].set_title(
        f"Wine 2D PCA ({wine_pca.explained_variance_ratio_.sum() * 100:.1f}% variance)"
    )
    axes[1].set_xlabel(f"PC1 ({wine_pca.explained_variance_ratio_[0] * 100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({wine_pca.explained_variance_ratio_[1] * 100:.1f}%)")
    axes[1].legend(loc="best")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Dimensionality Reduction to 2D using PCA", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"2D PCA projection saved to: {plot_path}")


if __name__ == "__main__":
    main()
