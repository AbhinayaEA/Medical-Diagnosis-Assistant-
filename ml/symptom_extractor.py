import re


# ---------------------------------------------------------
# Symptom dictionary
# ---------------------------------------------------------

SYMPTOMS = {

    "fever": [
        "fever",
        "high temperature",
        "high fever",
        "temperature"
    ],

    "cough": [
        "cough",
        "coughing"
    ],

    "fatigue": [
        "tired",
        "tiredness",
        "fatigue",
        "weak",
        "weakness",
        "exhausted",
        "exhaustion",
        "very tired",
        "extremely tired",
        "feeling tired",
        "feeling weak"
    ],

    "headache": [
        "headache",
        "head pain",
        "pain in my head"
    ],

    "breathing_difficulty": [
        "difficulty breathing",
        "breathing difficulty",
        "shortness of breath",
        "short of breath",
        "breathlessness",
        "hard to breathe",
        "hard breathing",
        "trouble breathing",
        "trouble with breathing",
        "difficulty in breathing",
        "problem breathing",
        "problems breathing"
    ],

    "chest_pain": [
        "chest pain",
        "pain in chest",
        "pain in my chest",
        "chest discomfort",
        "discomfort in chest",
        "chest pressure"
    ],

    "frequent_urination": [
        "frequent urination",
        "frequently urinate",
        "urinate frequently",
        "pee frequently",
        "frequent bathroom",
        "going to the bathroom frequently",
        "urinating often",
        "pee often"
    ],

    "increased_thirst": [
        "increased thirst",
        "very thirsty",
        "excessive thirst",
        "thirsty",
        "feeling thirsty",
        "extreme thirst"
    ],

    "joint_pain": [
        "joint pain",
        "pain in joints",
        "painful joints",
        "pain in my joints",
        "joint discomfort",
        "joints hurt",
        "my joints hurt"
    ]
}


# ---------------------------------------------------------
# Negation words
# ---------------------------------------------------------

NEGATION_WORDS = [
    "no",
    "not",
    "don't",
    "do not",
    "doesn't",
    "does not",
    "didn't",
    "did not",
    "without",
    "never",
    "haven't",
    "have not",
    "hasn't",
    "has not"
]


# ---------------------------------------------------------
# Normalize text
# ---------------------------------------------------------

def normalize_text(text):

    text = text.lower()

    # Remove punctuation
    text = re.sub(r"[^a-z0-9\s']", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ---------------------------------------------------------
# Check whether a symptom is negated
# ---------------------------------------------------------

def is_negated(text, keyword):

    positions = [
        match.start()
        for match in re.finditer(
            re.escape(keyword),
            text
        )
    ]

    for position in positions:

        # Look at words immediately before the symptom
        previous_text = text[
            max(0, position - 50):position
        ]

        previous_words = previous_text.split()

        # Check the last few words
        window = previous_words[-5:]

        for negation in NEGATION_WORDS:

            if negation in window:

                return True

    return False


# ---------------------------------------------------------
# Extract symptoms
# ---------------------------------------------------------

def extract_symptoms(text):

    text = normalize_text(text)

    detected = {}

    for symptom, keywords in SYMPTOMS.items():

        detected[symptom] = 0

        for keyword in keywords:

            if keyword in text:

                if not is_negated(text, keyword):

                    detected[symptom] = 1
                    break

    return detected