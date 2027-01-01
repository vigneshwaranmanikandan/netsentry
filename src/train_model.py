
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve

from preprocessing import (
    clean_data,
    build_preprocessor
)

TRAIN_PATH = "data/UNSW_NB15_training-set.csv"
MODEL_PATH = "models/netsentry_model.pkl"

TARGET_FALSE_POSITIVE_RATE = 0.05


def train_model():
    print("Loading training dataset...")
    df = pd.read_csv(TRAIN_PATH)
    print("Training dataset shape:", df.shape)

    if "label" not in df.columns:
        raise ValueError("The dataset must contain a 'label' column.")

    y = pd.to_numeric(df["label"], errors="raise").astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("The label column must contain only 0 and 1.")

    # Remove labels and identifiers from model features.
    X, numerical, categorical = clean_data(df)

    if len(X) != len(y):
        raise ValueError("Feature rows and labels are not aligned.")

    # Use labels only to select normal records. The model never receives
    # attack labels and is fitted only on normal traffic.
    normal_mask = (y == 0)
    X_normal = X.loc[normal_mask].copy()

    if len(X_normal) < 100:
        raise ValueError("Not enough normal records for normal-only training.")

    X_train, X_val_normal = train_test_split(
        X_normal,
        test_size=0.20,
        random_state=42
    )

    print("Normal records available:", len(X_normal))
    print("Normal model-training records:", len(X_train))
    print("Normal validation records:", len(X_val_normal))
    print("Numerical features:", len(numerical))
    print("Categorical features:", len(categorical))

    print("\nBuilding preprocessing pipeline...")
    preprocessor = build_preprocessor(numerical, categorical)

    # Fit preprocessing ONLY on normal training records.
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val_normal)

    print("Processed training shape:", X_train_processed.shape)
    print("\nTraining normal-only Isolation Forest...")

    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        max_samples="auto",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_processed)

    # Isolation Forest gives lower score_samples() values to more unusual
    # observations. Negating makes larger values mean more anomalous.
    normal_validation_scores = -model.score_samples(X_val_processed)

    # Calibrate only against held-out NORMAL records. This targets an
    # approximately 5% false-positive rate on normal validation traffic.
    threshold = float(
        np.quantile(
            normal_validation_scores,
            1.0 - TARGET_FALSE_POSITIVE_RATE
        )
    )

    validation_predictions = normal_validation_scores >= threshold
    observed_fpr = float(validation_predictions.mean())

    training_scores = -model.score_samples(X_train_processed)

    os.makedirs("models", exist_ok=True)

    artifact = {
        "preprocessor": preprocessor,
        "model": model,
        "features": X.columns.tolist(),
        "numerical": numerical,
        "categorical": categorical,
        "threshold": threshold,
        "score_direction": "higher_is_more_anomalous",
        "training_score_min": float(training_scores.min()),
        "training_score_max": float(training_scores.max()),
        "target_false_positive_rate": TARGET_FALSE_POSITIVE_RATE,
        "normal_validation_false_positive_rate": observed_fpr,
        "training_strategy": "normal_only"
    }

    joblib.dump(artifact, MODEL_PATH)

    print("\nTraining completed!")
    print("Training strategy: normal-only")
    print("Training records:", len(X_train))
    print("Normal validation records:", len(X_val_normal))
    print("Feature count:", len(X.columns))
    print("Target validation false-positive rate:",
            TARGET_FALSE_POSITIVE_RATE)
    print("Observed validation false-positive rate:",
            round(observed_fpr, 4))
    print("Selected anomaly threshold:", threshold)
    print("Model saved:", MODEL_PATH)


if __name__ == "__main__":
    train_model()
