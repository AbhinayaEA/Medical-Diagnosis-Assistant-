# Medical Diagnosis Assistant – ML & RAG Based Medical Information System

An educational medical information assistant built using **Machine Learning, Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), FastAPI, and Streamlit**.

The application analyzes user-entered symptoms using a machine learning classifier and retrieves relevant information from a medical document knowledge base to generate context-based answers. It also supports PDF-based question answering and conversational medical information queries.

> **Disclaimer:** This project is developed for educational and informational purposes only. It is not a medical diagnostic system and must not be used to diagnose diseases, prescribe medicines, or replace professional medical advice.

---

## 1. Project Overview

Medical information is available across many documents, making it difficult for users to locate relevant information quickly.

This project combines machine learning and Retrieval-Augmented Generation to provide an interactive way to explore medical information.

The system includes three main capabilities:

- **Symptom Analysis:** Extracts supported symptoms from user input and uses a trained ML classifier to predict a possible category for further educational information.
- **Medical PDF Question Answering:** Retrieves relevant content from the medical document knowledge base and generates answers using an LLM.
- **Medical Chat:** Provides a conversational interface for asking medical-information questions.

The system uses a local LLM through Ollama and a vector-based retrieval pipeline to ground responses in available documents.

## 2. Key Features

### Symptom Analysis
- Accepts symptoms in natural-language text.
- Extracts supported symptoms using a keyword-based symptom extraction module.
- Uses a trained machine learning classification pipeline.
- Provides a confidence-based prediction flow.
- Uses retrieved medical information to provide additional educational context.

### Retrieval-Augmented Generation (RAG)
- Processes medical PDF documents.
- Splits document content into smaller text chunks.
- Generates vector embeddings using Sentence Transformers.
- Stores and searches vectors using FAISS.
- Uses a Cross-Encoder model to rerank retrieved documents.
- Generates answers using the Ollama LLM.
- Provides document and page information where available.

### PDF Question Answering
- Supports PDF uploads through the backend.
- Processes uploaded PDFs for question answering.
- Retrieves relevant chunks from the uploaded document.
- Uses an LLM to generate context-based answers.

### Medical Chat
- Supports conversational medical-information queries.
- Maintains a limited conversation history in backend memory.
- Uses previous messages as context for follow-up questions.

### Web Application and API
- Streamlit frontend with an interactive dashboard.
- FastAPI backend for application services.
- Swagger UI for API testing.
- Input validation and error handling for API requests.

## 3. Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Frontend | Streamlit |
| Backend | FastAPI |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| NLP / Symptom Extraction | Python keyword-based extraction |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Document Processing | PyPDF |
| Reranking | Cross-Encoder |
| Large Language Model | Llama 3.2 (3B) |
| Local LLM Runtime | Ollama |
| API Testing | Swagger UI |
| Model Storage | Pickle |
| Version Control | Git and GitHub |

## 4. System Architecture

```text
                  USER
                    |
                    v
          STREAMLIT FRONTEND
                    |
                    v
             FASTAPI BACKEND
                    |
       +------------+-------------+
       |            |             |
       v            v             v
  SYMPTOM        MEDICAL        PDF UPLOAD
  ANALYSIS        CHAT          PROCESSING
       |            |             |
       v            v             v
  SYMPTOM       CONVERSATION    PDF TEXT
  EXTRACTION     CONTEXT       EXTRACTION
       |            |             |
       v            +-------------+
  ML CLASSIFIER                 |
       |                        v
       v                  TEXT CHUNKING
  PREDICTION                    |
       |                        v
       +----------------> EMBEDDINGS
                                |
                                v
                         FAISS RETRIEVAL
                                |
                                v
                         CROSS-ENCODER
                            RERANKING
                                |
                                v
                          OLLAMA LLM
                                |
                                v
                         GENERATED ANSWER
                                |
                                v
                         STREAMLIT OUTPUT
```

## 5. Machine Learning Module

The project uses a supervised machine learning classification approach to classify symptom patterns into predefined categories.

### Dataset Information

- Number of records: 20
- Number of symptom features: 9
- Number of target categories: 8

### Symptom Features

- Fever
- Cough
- Fatigue
- Headache
- Breathing difficulty
- Chest pain
- Frequent urination
- Increased thirst
- Joint pain

### Classification Categories

1. Anaemia
2. Arthritis
3. Asthma
4. Cardiovascular
5. Dengue
6. Diabetes
7. Respiratory Infection
8. Tuberculosis

### Machine Learning Algorithms

The training module evaluates the following algorithms:

- Logistic Regression
- Random Forest Classifier
- Support Vector Classifier (SVC)

The selected model is saved for later prediction.

### Model Evaluation

The project includes separate evaluation scripts for held-out testing and cross-validation.

**Held-out evaluation results:**

| Metric | Score |
|---|---:|
| Accuracy | 87.50% |
| Precision | 81.25% |
| Recall | 87.50% |
| F1-score | 83.33% |

**Two-fold cross-validation results:**

| Metric | Average Score |
|---|---:|
| Accuracy | 80.00% |
| Precision | 76.67% |
| Recall | 80.00% |
| F1-score | 77.50% |

**Important evaluation limitation:** The dataset is extremely small, with only 20 records across eight categories. These results are experimental and are not evidence of clinical accuracy or reliable real-world disease prediction.

## 6. RAG Module

The RAG pipeline retrieves relevant information from medical documents before generating an answer.

### RAG Workflow

1. Load medical PDF documents.
2. Extract text from the documents.
3. Split text into smaller chunks.
4. Generate embeddings using Sentence Transformers.
5. Store the vectors in FAISS.
6. Retrieve relevant chunks for a user query.
7. Rerank retrieved chunks using a Cross-Encoder.
8. Pass the relevant context to the Llama 3.2 model.
9. Generate an answer based on the retrieved information.

### Knowledge Base

The current knowledge base contains:

- 19 PDF documents
- 856 pages
- 2,997 text chunks / vectors

The documents cover topics such as anaemia, arthritis, asthma, chronic kidney disease, COPD, dengue, depression, heart disease, hepatitis, hypertension, malaria, migraine, nutrition, physical activity, respiratory disease, stroke, tobacco health, and tuberculosis.

### Retrieval Evaluation

The RAG retrieval evaluation produced the following results:

| Metric | Result |
|---|---:|
| Recall@5 | 0.8889 |
| Mean Reciprocal Rank (MRR) | 0.8611 |
| Average Similarity | 0.6138 |
| Average Rerank Score | 2.7904 |

These results measure retrieval performance on the project's evaluation questions. They do not measure medical correctness.

### Answer Grounding Evaluation

An LLM-based evaluation was performed on 10 questions:

| Result | Count |
|---|---:|
| Grounded | 7 |
| Partially Grounded | 3 |
| Ungrounded | 0 |

This is an experimental LLM-as-judge evaluation, not a human-verified medical accuracy assessment.

## 7. Project Structure

```text
MedicalDiagnosisAssistant/
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── rag_pipeline.py
│   ├── medical_assistant.py
│   └── pdf_rag.py
│
├── frontend/
│   └── app.py
│
├── ml/
│   ├── __init__.py
│   ├── train.py
│   ├── predict.py
│   ├── symptom_extractor.py
│   ├── evaluate.py
│   ├── evaluate_cv.py
│   ├── evaluate_grounding.py
│   ├── evaluate_rag.py
│   └── dataset.csv
│
├── utils/
│   ├── __init__.py
│   ├── pdf_processor.py
│   ├── text_processor.py
│   └── embedding.py
│
├── scripts/
│   ├── __init__.py
│   └── build_index.py
│
├── tests/
│   └── test_text_processor.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── knowledge_base/
│
├── models/
│   ├── symptom_classifier.pkl
│   └── label_encoder.pkl
│
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
├── run_backend.ps1
└── run_frontend.ps1
```

## 8. Installation and Setup

### Prerequisites

Install the following:

- Python 3.12
- Git
- Ollama
- GitHub account

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/MedicalDiagnosisAssistant.git
cd MedicalDiagnosisAssistant
```

Replace `YOUR_USERNAME` with your GitHub username.

### Step 2: Create a Virtual Environment

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Install and Start Ollama

Download Ollama from:

https://ollama.com/

Pull the model:

```bash
ollama pull llama3.2:3b
```

Start the Ollama server if it is not already running:

```bash
ollama serve
```

The application uses the local Ollama service at:

```text
http://localhost:11434
```

### Step 5: Prepare the Knowledge Base

Place authorized medical PDF documents in:

```text
data/raw/
```

Build the vector index:

```bash
python -m scripts.build_index
```

This creates the FAISS index and document metadata in:

```text
data/knowledge_base/
```

Run this step when setting up the project with a new or empty knowledge base.

### Step 6: Train the ML Model

```bash
python -m ml.train
```

The trained model files are saved in:

```text
models/
```

If the repository already includes compatible trained model files, this step may not be necessary.

## 9. Running the Application

Keep Ollama, FastAPI, and Streamlit running while using the application.

### Terminal 1: Start Ollama

```bash
ollama serve
```

### Terminal 2: Start FastAPI Backend

Activate the virtual environment and run:

```powershell
.\venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

Swagger API documentation:

```text
http://127.0.0.1:8000/docs
```

### Terminal 3: Start Streamlit Frontend

Activate the virtual environment and run:

```powershell
.\venv\Scripts\Activate.ps1
streamlit run frontend/app.py
```

Frontend URL:

```text
http://localhost:8501
```

## 10. API Endpoints

The FastAPI backend provides the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Backend health / welcome endpoint |
| POST | `/analyze` | Analyze user-entered symptoms |
| POST | `/upload-pdf` | Upload a PDF |
| POST | `/process-pdf` | Process an uploaded PDF |
| POST | `/search-uploaded-pdf` | Ask questions about the uploaded PDF |
| POST | `/chat/new` | Create a chat session |
| POST | `/chat` | Send a chat message |
| GET | `/chat/{session_id}` | Retrieve chat history |
| DELETE | `/chat/{session_id}` | Delete a chat session |

You can explore and test the endpoints using Swagger UI at `http://127.0.0.1:8000/docs`.

## 11. Evaluation Scripts

The project includes evaluation scripts for different components.

**Evaluate the trained ML model:**

```bash
python -m ml.evaluate
```

**Perform cross-validation:**

```bash
python -m ml.evaluate_cv
```

**Evaluate RAG retrieval:**

```bash
python -m ml.evaluate_rag
```

**Evaluate answer grounding:**

```bash
python -m ml.evaluate_grounding
```

These scripts provide experimental performance measurements for the current dataset and evaluation questions.

## 12. Current Limitations

- The ML dataset contains only 20 records and is not suitable for clinical use.
- Symptom extraction is keyword-based and has limited handling of natural-language variations.
- The system does not connect to real medical devices or patient records.
- LLM responses may contain errors or incomplete information.
- Chat history and uploaded PDF retrieval data are maintained in backend memory and may be lost when the backend restarts.
- The system depends on locally installed Ollama and the required model.
- Evaluation scores are experimental and should not be interpreted as clinical performance.

## 13. Future Enhancements

- Expand the ML dataset using appropriately licensed and reliable sources.
- Improve symptom extraction using advanced NLP techniques.
- Add more robust negation and context detection.
- Improve RAG retrieval and answer-grounding evaluation.
- Add persistent storage for user sessions.
- Add authentication and role-based access control.
- Improve PDF processing and source citations.
- Add human-reviewed evaluation datasets.
- Optimize model performance for systems with limited RAM.

## 14. Disclaimer

This application is an academic project intended for learning and demonstration.

It does not provide medical diagnoses, treatment recommendations, or prescriptions. Its outputs may be inaccurate, incomplete, or outdated. Users should consult qualified healthcare professionals for medical concerns. Emergency symptoms require immediate professional medical attention.

## 15. Author

**Project:** Medical Diagnosis Assistant  
**Domain:** Machine Learning, Natural Language Processing, Retrieval-Augmented Generation, and Generative AI  
**Language:** Python


