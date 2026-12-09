import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import (
    RAW_DATA_DIR,
    KNOWLEDGE_BASE_DIR,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    FAISS_INDEX_PATH,
    DOCUMENTS_PATH,
)

from utils.pdf_processor import extract_pdf_pages
from utils.text_processor import chunk_text


def main():

    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    pages = []

    # --------------------------------------------------
    # 1. Find PDF files
    # --------------------------------------------------

    pdf_files = sorted(RAW_DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in:", RAW_DATA_DIR)
        return

    print("Found PDF files:", len(pdf_files))

    # --------------------------------------------------
    # 2. Extract text from PDFs
    # --------------------------------------------------

    for pdf in pdf_files:

        print("Reading:", pdf.name)

        try:

            extracted_pages = extract_pdf_pages(pdf)

            for page in extracted_pages:

                pages.append({
                    "source": pdf.name,
                    "page": page["page"],
                    "text": page["text"]
                })

        except Exception as e:

            print(f"ERROR reading {pdf.name}: {e}")

    if not pages:

        print("No readable PDF content found.")
        return

    print("Total pages:", len(pages))

    # --------------------------------------------------
    # 3. Create text chunks
    # --------------------------------------------------

    chunks = []

    for page in pages:

        page_chunks = chunk_text(
            page["text"],
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP
        )

        for piece in page_chunks:

            if piece.strip():

                chunks.append({
                    "source": page["source"],
                    "page": page["page"],
                    "text": piece
                })

    print("Total chunks:", len(chunks))

    if not chunks:

        print("No chunks were created.")
        return

    # --------------------------------------------------
    # 4. Generate embeddings
    # --------------------------------------------------

    print("Generating embeddings...")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    # --------------------------------------------------
    # 5. Create FAISS index
    # --------------------------------------------------

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print("FAISS vectors:", index.ntotal)

    # --------------------------------------------------
    # 6. Create knowledge-base directory
    # --------------------------------------------------

    KNOWLEDGE_BASE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # 7. Save FAISS index
    # --------------------------------------------------

    faiss.write_index(
        index,
        str(FAISS_INDEX_PATH)
    )

    # --------------------------------------------------
    # 8. Save document metadata
    # --------------------------------------------------

    with open(
        DOCUMENTS_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            chunks,
            f,
            indent=2,
            ensure_ascii=False
        )

    # --------------------------------------------------
    # 9. Final message
    # --------------------------------------------------

    print()
    print("========================================")
    print("INDEX BUILD COMPLETED")
    print("========================================")
    print("PDF files:", len(pdf_files))
    print("Pages:", len(pages))
    print("Chunks:", len(chunks))
    print("FAISS vectors:", index.ntotal)
    print()
    print("Index:", FAISS_INDEX_PATH)
    print("Documents:", DOCUMENTS_PATH)
    print("========================================")


if __name__ == "__main__":
    main()