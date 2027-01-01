
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    silhouette_score,
    davies_bouldin_score
)


def evaluate_detection(
    actual_labels,
    predictions,
    anomaly_scores
):

    actual_labels = pd.Series(
        actual_labels
    ).astype(int)

    predictions = pd.Series(
        predictions
    ).map({
        "Normal": 0,
        "Anomaly": 1
    })

    print("\nClassification Report")

    print(
        classification_report(
            actual_labels,
            predictions,
            zero_division=0
        )
    )

    print("\nConfusion Matrix")

    print(
        confusion_matrix(
            actual_labels,
            predictions
        )
    )

    auc = roc_auc_score(
        actual_labels,
        anomaly_scores
    )

    print("\nROC-AUC:", round(auc, 4))


def evaluate_clusters(X, labels):

    labels = pd.Series(labels)

    valid = labels != -1

    X_valid = X[valid]
    labels_valid = labels[valid]

    if labels_valid.nunique() < 2:
        return None

    if len(labels_valid) <= labels_valid.nunique():
        return None

    return {
        "Silhouette Score": silhouette_score(
            X_valid,
            labels_valid
        ),
        "Davies-Bouldin Index": davies_bouldin_score(
            X_valid,
            labels_valid
        )
    }
