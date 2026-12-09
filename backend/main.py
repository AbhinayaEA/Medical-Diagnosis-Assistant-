
import logging
import uuid

from pathlib import Path

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from pydantic import BaseModel, Field

from backend.medical_assistant import MedicalAssistant
from backend.pdf_rag import PDFRAG


# =========================================================
# Logging
# =========================================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# =========================================================
# Paths and upload configuration
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "data" / "raw"

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MAX_PDF_SIZE = 10 * 1024 * 1024  # 10 MB

CHUNK_SIZE = 64 * 1024  # 64 KB


# =========================================================
# FastAPI application
# =========================================================

app = FastAPI(
    title="Medical Information Assistant API",
    description=(
        "Educational medical information assistant "
        "using Machine Learning, RAG and LLM."
    ),
    version="1.1"
)


# =========================================================
# Load AI components
# =========================================================

logger.info("Loading Medical Assistant...")

assistant = MedicalAssistant()

logger.info("Loading PDF RAG...")

pdf_rag = PDFRAG()

logger.info("All AI components loaded successfully.")


# =========================================================
# Uploaded PDF memory
# =========================================================

uploaded_pdf_index = None

uploaded_pdf_chunks = []


# =========================================================
# Conversation memory
# =========================================================

conversation_store = {}


# =========================================================
# Request models and validation
# =========================================================

class SymptomRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )


class PDFQuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )


class ChatRequest(BaseModel):

    session_id: str | None = Field(
        default=None,
        max_length=36
    )

    question: str = Field(
        min_length=1,
        max_length=2000
    )


# =========================================================
# Common question validation
# =========================================================

def validate_question(question: str):

    if not question or not question.strip():

        raise HTTPException(
            status_code=400,
            detail="Please enter a valid question."
        )


# =========================================================
# Common PDF upload function
# =========================================================

async def save_pdf_upload(file: UploadFile):

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No file selected."
        )

    original_name = file.filename.replace("\\", "/").split("/")[-1]

    if not original_name.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # Read the beginning of the file to check PDF signature.

    header = await file.read(1024)

    if b"%PDF-" not in header:

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid PDF."
        )

    # Generate a unique filename instead of using
    # the user-provided filename as a disk path.

    unique_name = f"{uuid.uuid4().hex}.pdf"

    file_path = UPLOAD_DIR / unique_name

    total_size = 0

    try:

        with open(file_path, "wb") as buffer:

            buffer.write(header)

            total_size += len(header)

            if total_size > MAX_PDF_SIZE:

                raise HTTPException(
                    status_code=413,
                    detail="PDF exceeds the 10 MB upload limit."
                )

            while True:

                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_PDF_SIZE:

                    raise HTTPException(
                        status_code=413,
                        detail="PDF exceeds the 10 MB upload limit."
                    )

                buffer.write(chunk)

        return original_name, file_path, total_size

    except HTTPException:

        file_path.unlink(missing_ok=True)

        raise

    except Exception:

        file_path.unlink(missing_ok=True)

        logger.exception("PDF upload failed.")

        raise HTTPException(
            status_code=500,
            detail="Could not save the uploaded PDF."
        )


# =========================================================
# Home
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Medical Information Assistant API is running",
        "status": "success"
    }


# =========================================================
# Symptom Analysis
# =========================================================

@app.post("/analyze")
def analyze(request: SymptomRequest):

    validate_question(request.question)

    try:

        result = assistant.analyze(
            request.question.strip()
        )

        return result

    except Exception:

        logger.exception("Symptom analysis failed.")

        raise HTTPException(
            status_code=500,
            detail=(
                "Symptom analysis could not be completed. "
                "Please try again later."
            )
        )


# =========================================================
# Upload PDF
# =========================================================

@app.post("/upload-pdf")
async def upload_pdf(
    file: UploadFile = File(...)
):

    try:

        original_name, file_path, file_size = (
            await save_pdf_upload(file)
        )

        return {
            "message": "PDF uploaded successfully",
            "filename": original_name,
            "size_bytes": file_size
        }

    finally:

        await file.close()


# =========================================================
# Process uploaded PDF
# =========================================================

@app.post("/process-pdf")
async def process_pdf(
    file: UploadFile = File(...)
):

    global uploaded_pdf_index
    global uploaded_pdf_chunks

    try:

        original_name, file_path, file_size = (
            await save_pdf_upload(file)
        )

        try:

            new_index, new_chunks = pdf_rag.process_pdf(
                file_path
            )

            if new_index is None or not new_chunks:

                raise ValueError(
                    "No readable content was extracted from the PDF."
                )

            pages = sorted(
                set(
                    chunk["page"]
                    for chunk in new_chunks
                )
            )

            # Update global state only after successful processing.

            uploaded_pdf_index = new_index
            uploaded_pdf_chunks = new_chunks

            return {
                "message": "PDF processed successfully",
                "filename": original_name,
                "size_bytes": file_size,
                "pages": len(pages),
                "chunks": len(new_chunks)
            }

        except Exception:

            logger.exception("PDF processing failed.")

            raise HTTPException(
                status_code=422,
                detail=(
                    "Could not process this PDF. "
                    "It may be damaged, encrypted, or contain "
                    "no readable text."
                )
            )

    finally:

        await file.close()


# =========================================================
# Ask question about uploaded PDF
# =========================================================

@app.post("/search-uploaded-pdf")
async def search_uploaded_pdf(
    request: PDFQuestionRequest
):

    validate_question(request.question)

    if uploaded_pdf_index is None:

        raise HTTPException(
            status_code=400,
            detail="Please upload and process a PDF first."
        )

    try:

        result = pdf_rag.ask(
            question=request.question.strip(),
            index=uploaded_pdf_index,
            chunks=uploaded_pdf_chunks,
            top_k=request.top_k,
            rerank_k=3
        )

        return result

    except Exception:

        logger.exception("Uploaded PDF question answering failed.")

        raise HTTPException(
            status_code=500,
            detail="Could not answer the PDF question."
        )


# =========================================================
# Create a new chat session
# =========================================================

@app.post("/chat/new")
def create_chat_session():

    session_id = str(uuid.uuid4())

    conversation_store[session_id] = []

    return {
        "session_id": session_id,
        "message": "New chat session created."
    }


# =========================================================
# Medical Chat
# =========================================================

@app.post("/chat")
def chat(request: ChatRequest):

    validate_question(request.question)

    # -----------------------------------------------------
    # Create or validate session
    # -----------------------------------------------------

    session_id = request.session_id

    if session_id:

        try:

            uuid.UUID(session_id)

        except ValueError:

            raise HTTPException(
                status_code=400,
                detail="Invalid chat session ID."
            )

    else:

        session_id = str(uuid.uuid4())

    if session_id not in conversation_store:

        conversation_store[session_id] = []

    history = conversation_store[session_id]

    # -----------------------------------------------------
    # Get recent conversation
    # -----------------------------------------------------

    recent_history = history[-6:]

    if recent_history:

        history_text = "\n".join(
            [
                f"{item['role'].upper()}: {item['message']}"
                for item in recent_history
            ]
        )

        contextual_question = f"""
Previous conversation:

{history_text}

Current user question:

{request.question}

Use the previous conversation only when it
helps understand the current question.

Answer the current question using the
medical knowledge available in the RAG
knowledge base.
"""

    else:

        contextual_question = request.question.strip()

    # -----------------------------------------------------
    # Run RAG
    # -----------------------------------------------------

    try:

        result = assistant.rag.ask(
            contextual_question,
            top_k=5
        )

        answer = result.get("answer")

        if not answer:

            raise ValueError("RAG returned an empty answer.")

        sources = result.get("sources", [])

    except Exception:

        logger.exception("Chat processing failed.")

        raise HTTPException(
            status_code=500,
            detail=(
                "The medical assistant could not process "
                "your question. Please try again."
            )
        )

    # -----------------------------------------------------
    # Save conversation
    # -----------------------------------------------------

    history.append({
        "role": "user",
        "message": request.question.strip()
    })

    history.append({
        "role": "assistant",
        "message": answer
    })

    # Keep only the latest 12 messages.

    if len(history) > 12:

        conversation_store[session_id] = history[-12:]

    # -----------------------------------------------------
    # Return response
    # -----------------------------------------------------

    return {
        "session_id": session_id,
        "question": request.question.strip(),
        "answer": answer,
        "sources": sources,
        "conversation_length": len(
            conversation_store[session_id]
        )
    }


# =========================================================
# Get conversation history
# =========================================================

@app.get("/chat/{session_id}")
def get_chat_history(session_id: str):

    try:

        uuid.UUID(session_id)

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Invalid chat session ID."
        )

    if session_id not in conversation_store:

        raise HTTPException(
            status_code=404,
            detail="Chat session not found."
        )

    return {
        "session_id": session_id,
        "history": conversation_store[session_id]
    }


# =========================================================
# Clear conversation
# =========================================================

@app.delete("/chat/{session_id}")
def clear_chat(session_id: str):

    try:

        uuid.UUID(session_id)

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Invalid chat session ID."
        )

    if session_id not in conversation_store:

        raise HTTPException(
            status_code=404,
            detail="Chat session not found."
        )

    del conversation_store[session_id]

    return {
        "message": "Conversation cleared.",
        "session_id": session_id
    }
