
import joblib
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.model_selection import train_test_split


# =========================================================
# Paths
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "ml" / "dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "symptom_classifier.pkl"
ENCODER_PATH = BASE_DIR / "models" / "label_encoder.pkl"


# =========================================================
# Load dataset
# =========================================================

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH)

X = df.drop(columns=["category"])
y = df["category"]

print("Total records:", len(df))
print("Number of features:", X.shape[1])
print("Number of categories:", y.nunique())


# =========================================================
# Check dataset size
# =========================================================

class_counts = y.value_counts()

print("\nRecords per category:")
print(class_counts)

if class_counts.min() < 2:
    raise ValueError(
        "Each category must contain at least 2 records "
        "for stratified evaluation."
    )


# =========================================================
# Split dataset
# =========================================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)


# =========================================================
# Load trained model and encoder
# =========================================================

print("\nLoading trained model...")

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)


# =========================================================
# Encode test labels
# =========================================================

y_test_encoded = label_encoder.transform(y_test)


# =========================================================
# Generate predictions
# =========================================================

print("Generating predictions...")

y_pred = model.predict(X_test)


# =========================================================
# Calculate metrics
# =========================================================

accuracy = accuracy_score(y_test_encoded, y_pred)

precision = precision_score(
    y_test_encoded,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test_encoded,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test_encoded,
    y_pred,
    average="weighted",
    zero_division=0
)


# =========================================================
# Display evaluation metrics
# =========================================================

print("\n" + "=" * 55)
print("ML MODEL EVALUATION")
print("=" * 55)

print("Training records:", len(X_train))
print("Testing records :", len(X_test))

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")


# =========================================================
# Classification report
# =========================================================

print("\n" + "=" * 55)
print("CLASSIFICATION REPORT")
print("=" * 55)

print(
    classification_report(
        y_test_encoded,
        y_pred,
        labels=list(range(len(label_encoder.classes_))),
        target_names=label_encoder.classes_,
        zero_division=0
    )
)


# =========================================================
# Confusion matrix
# =========================================================

matrix = confusion_matrix(
    y_test_encoded,
    y_pred,
    labels=list(range(len(label_encoder.classes_)))
)

print("\n" + "=" * 55)
print("CONFUSION MATRIX")
print("=" * 55)

print("Category order:")
print(list(label_encoder.classes_))

print(matrix)


# =========================================================
# Evaluation note
# =========================================================

print("\n" + "=" * 55)
print("IMPORTANT EVALUATION NOTE")
print("=" * 55)

print(
    "This is a small demonstration dataset. "
    "The metrics are not evidence of clinical accuracy."
)

print("\nEvaluation completed.")
