import requests
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder

from utils.pdf_processor import extract_pdf_pages
from utils.text_processor import chunk_pages


class PDFRAG:

    def __init__(self):

        print("Loading PDF embedding model...")

        self.embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        print("Loading Cross-Encoder reranker...")

        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        print("PDF RAG ready.")

    # ========================================================
    # PROCESS PDF
    # ========================================================

    def process_pdf(self, pdf_path):

        print("\nProcessing PDF:")
        print(pdf_path)

        pages = extract_pdf_pages(
            pdf_path
        )

        if not pages:
            raise ValueError(
                "No text could be extracted from PDF."
            )

        chunks = chunk_pages(
            pages
        )

        if not chunks:
            raise ValueError(
                "No text chunks were generated."
            )

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        print(
            "Pages extracted:",
            len(pages)
        )

        print(
            "Chunks generated:",
            len(chunks)
        )

        # ====================================================
        # EMBEDDINGS
        # ====================================================

        print("Generating embeddings...")

        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = embeddings.astype(
            "float32"
        )

        # ====================================================
        # FAISS
        # ====================================================

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(
            dimension
        )

        index.add(
            embeddings
        )

        print(
            "FAISS vectors:",
            index.ntotal
        )

        return index, chunks

    # ========================================================
    # RETRIEVAL
    # ========================================================

    def retrieve(
        self,
        index,
        chunks,
        question,
        top_k=10
    ):

        query_embedding = self.embedding_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = query_embedding.astype(
            "float32"
        )

        search_k = min(
            top_k,
            len(chunks)
        )

        scores, indices = index.search(
            query_embedding,
            search_k
        )

        results = []

        for score, idx in zip(
            scores[0],
            indices[0]
        ):

            if idx == -1:
                continue

            result = chunks[idx].copy()

            result["similarity"] = float(
                score
            )

            results.append(
                result
            )

        return results

    # ========================================================
    # RERANKING
    # ========================================================

    def rerank(
        self,
        question,
        documents,
        top_k=3
    ):

        if not documents:
            return []

        pairs = []

        for document in documents:

            pairs.append(
                (
                    question,
                    document["text"]
                )
            )

        scores = self.reranker.predict(
            pairs
        )

        for document, score in zip(
            documents,
            scores
        ):

            document["rerank_score"] = float(
                score
            )

        documents.sort(
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return documents[:top_k]

    # ========================================================
    # LLM ANSWER
    # ========================================================

    def generate_answer(
        self,
        question,
        documents
    ):

        if not documents:

            return (
                "I could not find relevant information "
                "in the uploaded document."
            )

        context_parts = []

        for i, document in enumerate(
            documents,
            start=1
        ):

            context_parts.append(
                f"""
Source {i}
File: {document['source']}
Page: {document['page']}

{document['text']}
"""
            )

        context = "\n".join(
            context_parts
        )

        prompt = f"""
You are an educational medical information assistant.

Answer the user's question using ONLY the provided
document context.

Do not:
- diagnose the user
- prescribe medication
- recommend a specific treatment
- invent medical facts
- invent sources
- invent page numbers
- claim certainty about a person's medical condition

If the document does not contain enough information,
clearly say that the available document does not provide
enough information.

Use the source and page information supplied in the context.

For urgent or potentially dangerous symptoms, advise the
user to seek emergency medical attention or contact their
local emergency medical service immediately.

User question:
{question}

Document context:
{context}

Provide a clear educational answer.

At the end write:

Educational information only. This does not replace
professional medical advice.
"""

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2:3b",
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()

        data = response.json()

        return data["response"]

    # ========================================================
    # COMPLETE PIPELINE
    # ========================================================

    def ask(
        self,
        question,
        index,
        chunks,
        top_k=10,
        rerank_k=3
    ):

        retrieved = self.retrieve(
            index,
            chunks,
            question,
            top_k
        )

        reranked = self.rerank(
            question,
            retrieved,
            rerank_k
        )

        answer = self.generate_answer(
            question,
            reranked
        )

        return {
            "question": question,
            "answer": answer,
            "sources": reranked
        }