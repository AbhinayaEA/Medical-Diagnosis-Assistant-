
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# =========================================================
# Paths
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"


# =========================================================
# Load dataset
# =========================================================

print("=" * 60)
print("STRATIFIED CROSS-VALIDATION EVALUATION")
print("=" * 60)

print("\nLoading dataset...")

df = pd.read_csv(DATASET_PATH)

X = df.drop(columns=["category"])
y = df["category"]

print("Total records:", len(df))
print("Number of features:", X.shape[1])
print("Number of categories:", y.nunique())


# =========================================================
# Check category distribution
# =========================================================

print("\nCategory distribution:")
print(y.value_counts())

if y.value_counts().min() < 2:
    raise ValueError(
        "Every category must contain at least 2 records "
        "for Stratified 2-Fold Cross-Validation."
    )


# =========================================================
# Create model pipeline
# =========================================================

pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "model",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    )
])


# =========================================================
# Stratified 2-Fold Cross-Validation
# =========================================================

cv = StratifiedKFold(
    n_splits=2,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision_weighted",
    "recall": "recall_weighted",
    "f1": "f1_weighted"
}

print("\nRunning 2-Fold Cross-Validation...")

results = cross_validate(
    pipeline,
    X,
    y,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)


# =========================================================
# Display fold-wise results
# =========================================================

print("\n" + "=" * 60)
print("FOLD-WISE RESULTS")
print("=" * 60)

for fold in range(2):

    print(f"\nFold {fold + 1}")

    print(
        f"Accuracy  : {results['test_accuracy'][fold]:.4f}"
    )

    print(
        f"Precision : {results['test_precision'][fold]:.4f}"
    )

    print(
        f"Recall    : {results['test_recall'][fold]:.4f}"
    )

    print(
        f"F1 Score  : {results['test_f1'][fold]:.4f}"
    )


# =========================================================
# Average metrics
# =========================================================

print("\n" + "=" * 60)
print("AVERAGE CROSS-VALIDATION RESULTS")
print("=" * 60)

print(
    f"Average Accuracy  : "
    f"{results['test_accuracy'].mean():.4f}"
)

print(
    f"Average Precision : "
    f"{results['test_precision'].mean():.4f}"
)

print(
    f"Average Recall    : "
    f"{results['test_recall'].mean():.4f}"
)

print(
    f"Average F1 Score  : "
    f"{results['test_f1'].mean():.4f}"
)


# =========================================================
# Generate cross-validated predictions
# =========================================================

predictions = cross_val_predict(
    pipeline,
    X,
    y,
    cv=cv
)


# =========================================================
# Overall classification report
# =========================================================

print("\n" + "=" * 60)
print("CROSS-VALIDATED CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y,
        predictions,
        labels=sorted(y.unique()),
        zero_division=0
    )
)


# =========================================================
# Confusion matrix
# =========================================================

labels = sorted(y.unique())

matrix = confusion_matrix(
    y,
    predictions,
    labels=labels
)

print("\n" + "=" * 60)
print("CROSS-VALIDATED CONFUSION MATRIX")
print("=" * 60)

print("Category order:")
print(labels)

print(matrix)


# =========================================================
# Final note
# =========================================================

print("\n" + "=" * 60)
print("EVALUATION COMPLETED")
print("=" * 60)

print(
    "Each record was used for testing once across the two folds."
)

print(
    "Results are experimental because the dataset contains "
    "only 20 records."
)

print(
    "These metrics do not establish clinical accuracy."
)
