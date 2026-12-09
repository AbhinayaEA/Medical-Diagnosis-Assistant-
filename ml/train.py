import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset.csv"
MODEL_DIR = BASE_DIR.parent / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    print("=" * 60)
    print("MEDICAL SYMPTOM CLASSIFICATION")
    print("=" * 60)

    # --------------------------------------------------
    # 1. Load dataset
    # --------------------------------------------------

    print("\nLoading dataset...")

    data = pd.read_csv(
        DATASET_PATH
    )

    print("Dataset shape:", data.shape)

    # --------------------------------------------------
    # 2. Separate features and target
    # --------------------------------------------------

    X = data.drop(
        columns=["category"]
    )

    y = data["category"]

    # --------------------------------------------------
    # 3. Encode target labels
    # --------------------------------------------------

    label_encoder = LabelEncoder()

    y_encoded = label_encoder.fit_transform(
        y
    )

    print("\nCategories:")

    for category in label_encoder.classes_:
        print("-", category)

    # --------------------------------------------------
    # 4. Train/test split
    # --------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.40,
        random_state=42,
        stratify=y_encoded
    )

    # --------------------------------------------------
    # 5. Models
    # --------------------------------------------------

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),

        "SVM":
            SVC(
                probability=True,
                random_state=42
            )
    }

    results = {}

    # --------------------------------------------------
    # 6. Train and evaluate
    # --------------------------------------------------

    print("\nTraining models...\n")

    for name, model in models.items():

        pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "model",
                model
            )
        ])

        pipeline.fit(
            X_train,
            y_train
        )

        predictions = pipeline.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        results[name] = {
            "model": pipeline,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }

        print("=" * 60)
        print(name)
        print("=" * 60)

        print(
            f"Accuracy : {accuracy:.4f}"
        )

        print(
            f"Precision: {precision:.4f}"
        )

        print(
            f"Recall   : {recall:.4f}"
        )

        print(
            f"F1 Score : {f1:.4f}"
        )

    # --------------------------------------------------
    # 7. Select model
    # --------------------------------------------------

    # For the project we will select the model
    # using F1 score on the held-out test set.

    selected_name = max(
        results,
        key=lambda name: results[name]["f1"]
    )

    selected_model = results[
        selected_name
    ]["model"]

    print("\n" + "=" * 60)
    print("SELECTED MODEL")
    print("=" * 60)

    print(selected_name)

    # --------------------------------------------------
    # 8. Save model
    # --------------------------------------------------

    joblib.dump(
        selected_model,
        MODEL_DIR / "symptom_classifier.pkl"
    )

    joblib.dump(
        label_encoder,
        MODEL_DIR / "label_encoder.pkl"
    )

    print("\nModel saved:")
    print(
        MODEL_DIR / "symptom_classifier.pkl"
    )

    print("\nLabel encoder saved:")
    print(
        MODEL_DIR / "label_encoder.pkl"
    )

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()