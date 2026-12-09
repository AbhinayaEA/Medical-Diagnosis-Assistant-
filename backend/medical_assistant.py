import joblib
import pandas as pd
from pathlib import Path

from backend.rag_pipeline import RAGPipeline
from ml.symptom_extractor import extract_symptoms


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "symptom_classifier.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"


# ---------------------------------------------------------
# Medical Assistant
# ---------------------------------------------------------

class MedicalAssistant:

    def __init__(self):

        print("Loading medical assistant...")

        # Load trained ML model
        self.model = joblib.load(MODEL_PATH)

        # Load label encoder
        self.label_encoder = joblib.load(ENCODER_PATH)

        # Load RAG pipeline
        self.rag = RAGPipeline()

        # Minimum model confidence required
        self.confidence_threshold = 0.30

        print("Medical assistant loaded.")


    # -----------------------------------------------------
    # Analyze user input
    # -----------------------------------------------------

    def analyze(self, user_text):

        # ---------------------------------------------
        # Basic validation
        # ---------------------------------------------

        if not user_text or not user_text.strip():

            return {
                "input": user_text,
                "detected_symptoms": [],
                "possible_category": None,
                "model_confidence": 0.0,
                "confidence_status": "No input",
                "answer": "Please enter some symptoms or a medical question.",
                "sources": []
            }


        # ---------------------------------------------
        # Step 1: Extract symptoms
        # ---------------------------------------------

        symptoms = extract_symptoms(user_text)


        # Convert detected symptoms into list

        detected_symptoms = [
            symptom
            for symptom, value in symptoms.items()
            if value == 1
        ]


        # ---------------------------------------------
        # Step 2: No symptoms detected
        # ---------------------------------------------

        if not detected_symptoms:

            return {
                "input": user_text,
                "detected_symptoms": [],
                "possible_category": None,
                "model_confidence": 0.0,
                "confidence_status": "Insufficient information",
                "answer": (
                    "I could not identify any supported symptoms from your "
                    "input. Please describe your symptoms more clearly. "
                    "This system provides educational medical information "
                    "only and does not provide a medical diagnosis."
                ),
                "sources": []
            }


        # ---------------------------------------------
        # Step 3: Convert symptoms to DataFrame
        # ---------------------------------------------

        data = pd.DataFrame([symptoms])


        # ---------------------------------------------
        # Step 4: ML prediction
        # ---------------------------------------------

        prediction = self.model.predict(data)

        category = self.label_encoder.inverse_transform(
            prediction
        )[0]


        # ---------------------------------------------
        # Step 5: Calculate model confidence
        # ---------------------------------------------

        model_confidence = 0.0

        if hasattr(self.model, "predict_proba"):

            probabilities = self.model.predict_proba(data)

            model_confidence = float(
                probabilities.max()
            )


        # ---------------------------------------------
        # Step 6: Determine confidence status
        # ---------------------------------------------

        if model_confidence >= self.confidence_threshold:

            confidence_status = "Model prediction available"

        else:

            confidence_status = "Low model confidence"


        # ---------------------------------------------
        # Step 7: Low-confidence handling
        # ---------------------------------------------

        if model_confidence < self.confidence_threshold:

            return {
                "input": user_text,
                "detected_symptoms": detected_symptoms,
                "possible_category": None,
                "model_confidence": round(model_confidence, 4),
                "confidence_status": confidence_status,
                "answer": (
                    "The available machine-learning model does not have "
                    "enough confidence to provide a category for these "
                    "symptoms. Please provide more detailed symptom "
                    "information. The result should not be interpreted "
                    "as a medical diagnosis."
                ),
                "sources": []
            }


        # ---------------------------------------------
        # Step 8: Create RAG query
        # ---------------------------------------------

        rag_query = (
            f"Medical information about {category}. "
            f"Symptoms mentioned: "
            f"{', '.join(detected_symptoms)}"
        )


        # ---------------------------------------------
        # Step 9: Retrieve information using RAG
        # ---------------------------------------------

        rag_result = self.rag.ask(
            rag_query,
            top_k=5
        )


        # ---------------------------------------------
        # Step 10: Return complete result
        # ---------------------------------------------

        return {

            "input": user_text,

            "detected_symptoms": detected_symptoms,

            "possible_category": category,

            "model_confidence": round(
                model_confidence,
                4
            ),

            "confidence_status": confidence_status,

            "answer": rag_result["answer"],

            "sources": rag_result["sources"]
        }