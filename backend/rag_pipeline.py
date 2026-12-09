import json
import requests
import faiss

from sentence_transformers import SentenceTransformer, CrossEncoder

from config import (
    FAISS_INDEX_PATH,
    DOCUMENTS_PATH,
    EMBEDDING_MODEL,
    OLLAMA_URL,
    LLM_MODEL,
    TOP_K
)


class RAGPipeline:

    def __init__(self):

        print("Loading embedding model...")

        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        print("Loading Cross-Encoder reranker...")

        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        print("Loading FAISS index...")

        self.index = faiss.read_index(
            str(FAISS_INDEX_PATH)
        )

        print("Loading documents...")

        with open(
            DOCUMENTS_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.documents = json.load(file)

        print("RAG pipeline loaded successfully.")


    def retrieve(self, query, top_k=TOP_K):

        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        search_k = min(
            top_k,
            len(self.documents)
        )

        scores, indices = self.index.search(
            query_embedding,
            search_k
        )

        results = []

        for score, index in zip(
            scores[0],
            indices[0]
        ):

            if index == -1:
                continue

            document = self.documents[index].copy()

            document["similarity"] = float(score)

            results.append(document)

        return results


    def rerank(self, query, documents, top_k=3):

        if not documents:
            return []

        pairs = [
            (query, document["text"])
            for document in documents
        ]

        scores = self.reranker.predict(pairs)

        for document, score in zip(
            documents,
            scores
        ):

            document["rerank_score"] = float(score)

        documents.sort(
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return documents[:top_k]


    def generate_answer(
        self,
        question,
        retrieved_documents
    ):

        if not retrieved_documents:

            return (
                "I could not find relevant information "
                "in the medical knowledge base."
            )

        context_parts = []

        for number, document in enumerate(
            retrieved_documents,
            start=1
        ):

            context_parts.append(
                f"""
Source {number}

File: {document['source']}
Page: {document['page']}

{document['text']}
"""
            )

        context = "\n".join(context_parts)

        prompt = f"""
You are an educational medical information assistant.

Answer the user's question using ONLY the
provided medical knowledge context.

Important rules:

1. Do not diagnose the user.
2. Do not prescribe medication.
3. Do not recommend a specific treatment.
4. Do not invent medical facts.
5. Do not invent sources.
6. Do not invent page numbers.
7. Do not claim certainty about a person's medical condition.
8. If the context does not contain enough information,
   clearly say that the available information is insufficient.
9. Use the supplied File and Page information when
   referring to sources.
10. For urgent or potentially dangerous symptoms,
    advise the user to seek emergency medical attention
    or contact their local emergency medical service.

User question:

{question}

Medical knowledge context:

{context}

Provide a clear educational answer.

At the end write:

Educational information only. This does not replace
professional medical advice.
"""

        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()

        return response.json()["response"]


    def ask(self, question, top_k=5):

        retrieved = self.retrieve(
            question,
            top_k=10
        )

        reranked = self.rerank(
            question,
            retrieved,
            top_k=top_k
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