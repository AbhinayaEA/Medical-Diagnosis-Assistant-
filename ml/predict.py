import joblib
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "models"


# Load trained model
model = joblib.load(
    MODEL_DIR / "symptom_classifier.pkl"
)

# Load category encoder
label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)


def predict_category(symptoms):

    data = pd.DataFrame([symptoms])

    prediction = model.predict(data)

    category = label_encoder.inverse_transform(
        prediction
    )[0]

    return category


def main():

    print("=" * 60)
    print("MEDICAL SYMPTOM CLASSIFIER")
    print("=" * 60)

    symptoms = {
        "fever": 0,
        "cough": 0,
        "fatigue": 1,
        "headache": 0,
        "breathing_difficulty": 0,
        "chest_pain": 0,
        "frequent_urination": 1,
        "increased_thirst": 1,
        "joint_pain": 0
    }

    category = predict_category(
        symptoms
    )

    print("\nInput symptoms:")

    for symptom, value in symptoms.items():

        if value == 1:
            print("✓", symptom)

    print("\nPossible condition category:")
    print(category)

    print(
        "\nNote: This is an educational "
        "classification result, not a medical diagnosis."
    )


if __name__ == "__main__":
    main()