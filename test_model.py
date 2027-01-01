
import pandas as pd

from src.detection import (
    load_model,
    detect_anomalies
)

from src.evaluation import evaluate_detection


TEST_PATH = "data/UNSW_NB15_testing-set.csv"


print("Loading testing dataset...")

df = pd.read_csv(TEST_PATH)

# Save actual labels separately
actual_labels = df["label"].copy()

print("Testing records:", len(df))

artifact = load_model()

print("Detecting anomalies...")

results, _ = detect_anomalies(
    df,
    artifact
)

print("\nDetection completed!")

print(
    results["Status"].value_counts()
)

print("\nEvaluating model...")

evaluate_detection(
    actual_labels,
    results["Status"],
    results["Anomaly Score"]
)


from sklearn.metrics import roc_auc_score

# Check whether higher scores indicate attacks
auc_normal_direction = roc_auc_score(
    actual_labels,
    results["Anomaly Score"]
)

# Check the opposite direction
auc_reverse_direction = roc_auc_score(
    actual_labels,
    -results["Anomaly Score"]
)

print("\nSCORE DIRECTION DIAGNOSTIC")

print(
    "Original ROC-AUC:",
    round(auc_normal_direction, 4)
)

print(
    "Reversed ROC-AUC:",
    round(auc_reverse_direction, 4)
)

# Compare score distributions
diagnostic = pd.DataFrame({
    "Actual Label": actual_labels,
    "Anomaly Score": results["Anomaly Score"]
})

print("\nAverage anomaly scores by actual label:")

print(
    diagnostic.groupby("Actual Label")[
        "Anomaly Score"
    ].agg(["mean", "median", "min", "max"])
)
