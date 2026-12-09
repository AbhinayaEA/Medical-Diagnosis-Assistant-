# Medical Diagnosis Assistant using ML + LLM + RAG

Educational/research project demonstrating PDF ingestion, embeddings, FAISS semantic retrieval, optional local LLM generation with Ollama, ML symptom-category classification, FastAPI and Streamlit.

IMPORTANT: This is not a medical diagnostic or treatment system. It must not replace a qualified healthcare professional.

## Setup
Python 3.12 recommended.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Put appropriately licensed medical PDFs in `data/raw/`, then run:

```powershell
python scripts/build_index.py
python ml/train.py
```

Run backend:

```powershell
uvicorn backend.main:app --reload
```

Run frontend in another terminal:

```powershell
streamlit run frontend/app.py
```

Optional local LLM:

```powershell
ollama pull llama3.2:3b
```
