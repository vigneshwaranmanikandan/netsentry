import numpy as np
import pandas as pd
import joblib

from sklearn.cluster import MiniBatchKMeans, DBSCAN
from sklearn.decomposition import TruncatedSVD


MODEL_PATH = "models/netsentry_model.pkl"


def discover_patterns(X_processed, n_clusters=4, sample_size=5000):
    n = min(sample_size, X_processed.shape[0])

    if n < n_clusters:
        raise ValueError("Not enough records for clustering.")

    rng = np.random.RandomState(42)
    indices = rng.choice(
        X_processed.shape[0],
        size=n,
        replace=False
    )
    X_sample = X_processed[indices]

    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10,
        batch_size=512
    )
    kmeans_labels = kmeans.fit_predict(X_sample)

    svd = TruncatedSVD(n_components=2, random_state=42)
    coordinates = svd.fit_transform(X_sample)

    # DBSCAN is applied to the 2D visualization representation.
    dbscan = DBSCAN(eps=0.8, min_samples=10)
    dbscan_labels = dbscan.fit_predict(coordinates)

    return {
        "indices": indices,
        "coordinates": coordinates,
        "kmeans_labels": kmeans_labels,
        "dbscan_labels": dbscan_labels,
        "explained_variance": svd.explained_variance_ratio_
    }



def load_model():
    return joblib.load(MODEL_PATH)


def prepare_input(df, artifact):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()

    features = artifact["features"]
    numerical = artifact["numerical"]

    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(
            "Missing required feature columns: " + ", ".join(missing)
        )

    # Keep exactly the feature columns and their training order.
    X = df[features].copy()

    for col in numerical:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)

    # Leave categorical missing values as NaN. The fitted preprocessing
    # pipeline's SimpleImputer handles them consistently with training.
    return X


def detect_anomalies(df, artifact):
    X = prepare_input(df, artifact)

    preprocessor = artifact["preprocessor"]
    model = artifact["model"]

    X_processed = preprocessor.transform(X)

    # Consistent score convention: larger = more anomalous.
    scores = -model.score_samples(X_processed)
    threshold = float(artifact["threshold"])

    status = np.where(
        scores >= threshold,
        "Anomaly",
        "Normal"
    )

    results = pd.DataFrame({
        "Anomaly Score": scores,
        "Status": status
    })
    results["Unusual Features"] = "See feature analysis"

    return results, X_processed

