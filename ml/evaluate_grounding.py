
import json
import re
import requests

from backend.rag_pipeline import RAGPipeline


QUESTIONS = [
    "What are the symptoms of anaemia?",
    "What are the symptoms of asthma?",
    "What are the symptoms of hypertension?",
    "What are the symptoms of dengue?",
    "What are the symptoms of malaria?",
    "What are the symptoms of tuberculosis?",
    "What are the symptoms of stroke?",
    "What is chronic kidney disease?",
    "What are the symptoms of migraine?",
    "What are the symptoms of hepatitis?"
]


VALID_LABELS = [
    "GROUNDED",
    "PARTIALLY GROUNDED",
    "UNGROUNDED"
]


def parse_evaluation(raw_response):

    # First try parsing the complete response.
    try:
        data = json.loads(raw_response)

    except json.JSONDecodeError:

        data = None

        # Extract JSON if extra text or Markdown is present.
        match = re.search(
            r"\{.*\}",
            raw_response,
            re.DOTALL
        )

        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = None

    # Validate the parsed JSON.
    if isinstance(data, dict):

        label = str(
            data.get("label", "UNKNOWN")
        ).upper().strip()

        if label in VALID_LABELS:
            return {
                "label": label,
                "reason": str(data.get("reason", ""))
            }

    # Fallback: extract a label from the raw response.
    match = re.search(
        r'"?label"?\s*:\s*"?'
        r'(GROUNDED|PARTIALLY GROUNDED|UNGROUNDED)',
        raw_response,
        re.IGNORECASE
    )

    if match:
        return {
            "label": match.group(1).upper(),
            "reason": raw_response
        }

    return {
        "label": "UNKNOWN",
        "reason": raw_response
    }


def evaluate_grounding(question, answer, documents):

    context_parts = []

    for index, document in enumerate(documents, start=1):

        context_parts.append(
            f"""
SOURCE {index}

File: {document['source']}
Page: {document['page']}

{document['text']}
"""
        )

    context = "\n".join(context_parts)

    prompt = f"""
You are evaluating a medical RAG system.

Determine whether the generated answer is supported
by the retrieved document context.

Do NOT judge whether the medical information is
generally true.

Only determine whether the answer is supported
by the supplied context.

User Question:
{question}

Retrieved Context:
{context}

Generated Answer:
{answer}

Classify the answer as exactly one of:

GROUNDED
PARTIALLY GROUNDED
UNGROUNDED

Definitions:

GROUNDED:
The important claims in the answer are supported
by the retrieved context.

PARTIALLY GROUNDED:
Some important claims are supported, but some
claims are not clearly supported.

UNGROUNDED:
Important claims are not supported by the context.

Return a valid JSON object with these two fields:
label and reason.

Example:
{{
    "label": "GROUNDED",
    "reason": "The important claims are supported by the sources."
}}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2:3b",
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0
            }
        },
        timeout=120
    )

    response.raise_for_status()

    raw_response = response.json()["response"].strip()

    return parse_evaluation(raw_response)


def main():

    print("=" * 70)
    print("RAG ANSWER GROUNDING EVALUATION")
    print("=" * 70)

    print("\nLoading RAG pipeline...")

    rag = RAGPipeline()

    print("RAG pipeline loaded.")

    grounded = 0
    partially_grounded = 0
    ungrounded = 0
    unknown = 0

    for number, question in enumerate(QUESTIONS, start=1):

        print("\n" + "-" * 70)

        print(f"Question {number}: {question}")

        try:

            retrieved = rag.retrieve(
                question,
                top_k=10
            )

            reranked = rag.rerank(
                question,
                retrieved,
                top_k=3
            )

            answer = rag.generate_answer(
                question,
                reranked
            )

            evaluation = evaluate_grounding(
                question,
                answer,
                reranked
            )

            label = evaluation.get(
                "label",
                "UNKNOWN"
            )

            reason = evaluation.get(
                "reason",
                ""
            )

        except Exception as error:

            label = "UNKNOWN"
            reason = str(error)

        if label == "GROUNDED":
            grounded += 1

        elif label == "PARTIALLY GROUNDED":
            partially_grounded += 1

        elif label == "UNGROUNDED":
            ungrounded += 1

        else:
            unknown += 1

        print(f"\nGrounding: {label}")
        print(f"Reason: {reason}")

    total = len(QUESTIONS)

    print("\n")

    print("=" * 70)
    print("FINAL GROUNDING RESULTS")
    print("=" * 70)

    print(f"Total questions       : {total}")

    print(
        f"Grounded answers      : {grounded} "
        f"({grounded / total * 100:.2f}%)"
    )

    print(
        f"Partially grounded    : {partially_grounded} "
        f"({partially_grounded / total * 100:.2f}%)"
    )

    print(
        f"Ungrounded answers    : {ungrounded} "
        f"({ungrounded / total * 100:.2f}%)"
    )

    print(
        f"Unknown results       : {unknown} "
        f"({unknown / total * 100:.2f}%)"
    )

    print("=" * 70)
    print("Grounding evaluation completed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
