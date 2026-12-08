"""
Week 3 Practice 6: Saving and Loading ML Models (joblib & pickle)
-----------------------------------------------------------------
Covers:
- Week 3 Overview Topic: Model saving/loading (joblib, pickle).
- Demonstrates persisting a K-Means model with joblib and a Scaler + PCA pipeline with pickle,
  loading them from disk, and verifying identical predictions on test flower measurements.
"""

import pickle
from pathlib import Path
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    """Train, save, reload, and verify K-Means (joblib) and PCA (pickle) models."""
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "iris.csv"
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib_path = output_dir / "kmeans_iris_model.joblib"
    pickle_path = output_dir / "scaler_and_pca.pkl"

    df = pd.read_csv(data_path)
    feature_cols = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]
    X = df[feature_cols]

    # 1. Build a Scikit-learn Pipeline (StandardScaler + KMeans) and save with joblib
    kmeans_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=3, random_state=42, n_init=10)),
        ]
    )
    kmeans_pipeline.fit(X)
    joblib.dump(kmeans_pipeline, joblib_path)
    print(f"Saved K-Means pipeline using joblib -> {joblib_path}")

    # 2. Fit a StandardScaler + PCA(n_components=2) bundle and save with pickle
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_scaled)

    pca_bundle = {"scaler": scaler, "pca": pca, "feature_names": feature_cols}
    with open(pickle_path, "wb") as f:
        pickle.dump(pca_bundle, f)
    print(f"Saved Scaler + PCA bundle using pickle -> {pickle_path}\n")

    # 3. Reload both artifacts from disk and verify identical outputs on sample inputs
    loaded_kmeans = joblib.load(joblib_path)
    with open(pickle_path, "rb") as f:
        loaded_bundle = pickle.load(f)

    sample_flowers = pd.DataFrame(
        [
            [5.1, 3.5, 1.4, 0.2],  # Typical Setosa
            [6.0, 2.9, 4.5, 1.5],  # Typical Versicolor
            [6.7, 3.1, 5.6, 2.4],  # Typical Virginica
        ],
        columns=feature_cols,
    )

    orig_preds = kmeans_pipeline.predict(sample_flowers)
    loaded_preds = loaded_kmeans.predict(sample_flowers)

    orig_pca_coords = pca.transform(scaler.transform(sample_flowers))
    loaded_pca_coords = loaded_bundle["pca"].transform(
        loaded_bundle["scaler"].transform(sample_flowers)
    )

    print("Sample Predictions Comparison (K-Means):")
    print(f"Original model predictions: {orig_preds.tolist()}")
    print(f"Reloaded model predictions: {loaded_preds.tolist()}")
    assert (orig_preds == loaded_preds).all(), "Loaded K-Means predictions do not match!"

    print("\nSample 2D PCA Coordinates (Reloaded Pickle Model):")
    print(pd.DataFrame(loaded_pca_coords, columns=["PC1", "PC2"]).round(4))
    assert (orig_pca_coords.round(10) == loaded_pca_coords.round(10)).all()

    print("\nVerification passed: reloaded joblib and pickle models produce identical outputs.")


if __name__ == "__main__":
    main()
