"""
Week 3 Practice 5: PCA Explained Variance Ratio Analysis
------------------------------------------------------
Covers:
- Practice Question 4: Find explained variance ratio.
- Shows individual and cumulative explained variance across all components for Iris and Wine.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def analyze_variance(dataset_name: str, features_df: pd.DataFrame) -> np.ndarray:
    """Fit full PCA on scaled features, print variance table, and return ratios."""
    X_scaled = StandardScaler().fit_transform(features_df)
    pca = PCA()
    pca.fit(X_scaled)

    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)

    print(f"=== {dataset_name} ({features_df.shape[1]} features) ===")
    print(f"{'Component':>10} | {'Explained Variance Ratio':>24} | {'Cumulative Variance':>20}")
    print("-" * 62)
    for i, (ratio, cum) in enumerate(zip(ratios, cumulative), start=1):
        print(f"{f'PC{i}':>10} | {ratio:>24.4f} | {cum:>19.2%}")
    print()
    return ratios


def main() -> None:
    """Compute and plot explained variance ratios for Iris and Wine datasets."""
    base_dir = Path(__file__).resolve().parent
    iris_df = pd.read_csv(base_dir / "data" / "iris.csv")
    wine_df = pd.read_csv(base_dir / "data" / "wine.csv")

    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "pca_explained_variance.png"

    iris_ratios = analyze_variance("Iris Dataset", iris_df.drop(columns=["target", "species"]))
    wine_ratios = analyze_variance("Wine Dataset", wine_df.drop(columns=["target"]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, title, ratios in [
        (axes[0], "Iris Dataset (4 Components)", iris_ratios),
        (axes[1], "Wine Dataset (13 Components)", wine_ratios),
    ]:
        comps = np.arange(1, len(ratios) + 1)
        cum = np.cumsum(ratios)
        ax.bar(comps, ratios, alpha=0.7, color="#1f77b4", label="Individual Variance")
        ax.plot(comps, cum, marker="o", color="#d62728", linewidth=2, label="Cumulative Variance")
        ax.axhline(y=0.95, color="green", linestyle="--", linewidth=1.2, label="95% Threshold")
        ax.set_title(title)
        ax.set_xlabel("Principal Component")
        ax.set_ylabel("Explained Variance Ratio")
        ax.set_xticks(comps)
        ax.set_ylim(0, 1.08)
        ax.legend(loc="center right")
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("PCA Explained Variance Ratio (Scree & Cumulative)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"Explained variance plot saved to: {plot_path}")


if __name__ == "__main__":
    main()
