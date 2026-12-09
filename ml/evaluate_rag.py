import csv
from pathlib import Path

from backend.rag_pipeline import RAGPipeline


BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_FILE = BASE_DIR / "ml" / "rag_evaluation.csv"


def load_questions():

    questions = []

    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            questions.append({
                "question": row["question"],
                "expected_source": row["expected_source"]
            })

    return questions


def calculate_recall_at_k(results, expected_source):

    retrieved_sources = [
        result["source"]
        for result in results
    ]

    if expected_source in retrieved_sources:
        return 1

    return 0


def calculate_reciprocal_rank(results, expected_source):

    for position, result in enumerate(results, start=1):

        if result["source"] == expected_source:

            return 1 / position

    return 0


def main():

    print("=" * 60)
    print("RAG EVALUATION")
    print("=" * 60)

    questions = load_questions()

    print(
        f"Evaluation questions: {len(questions)}"
    )

    print("\nLoading RAG pipeline...")

    rag = RAGPipeline()

    print("RAG pipeline loaded.")

    recall_values = []

    reciprocal_rank_values = []

    similarity_values = []

    rerank_values = []


    for index, item in enumerate(
        questions,
        start=1
    ):

        question = item["question"]

        expected_source = item["expected_source"]


        print("\n" + "-" * 60)

        print(
            f"Question {index}: {question}"
        )

        print(
            f"Expected source: {expected_source}"
        )


        # FAISS retrieval

        retrieved = rag.retrieve(
            question,
            top_k=10
        )


        # Cross Encoder reranking

        reranked = rag.rerank(
            question,
            retrieved,
            top_k=5
        )


        # Recall@5

        recall = calculate_recall_at_k(
            reranked,
            expected_source
        )

        recall_values.append(recall)


        # Reciprocal Rank

        reciprocal_rank = calculate_reciprocal_rank(
            reranked,
            expected_source
        )

        reciprocal_rank_values.append(
            reciprocal_rank
        )


        # Similarity and reranking scores

        if reranked:

            similarity_values.extend(
                [
                    result["similarity"]
                    for result in reranked
                ]
            )

            rerank_values.extend(
                [
                    result["rerank_score"]
                    for result in reranked
                ]
            )


        print("\nRetrieved sources:")

        for position, result in enumerate(
            reranked,
            start=1
        ):

            print(
                f"{position}. "
                f"{result['source']} "
                f"| Page {result['page']} "
                f"| Similarity "
                f"{result['similarity']:.4f} "
                f"| Rerank "
                f"{result['rerank_score']:.4f}"
            )


        print(
            f"Recall@5: {recall}"
        )

        print(
            f"Reciprocal Rank: "
            f"{reciprocal_rank:.4f}"
        )


    # Final metrics

    recall_at_5 = (
        sum(recall_values)
        / len(recall_values)
    )


    mrr = (
        sum(reciprocal_rank_values)
        / len(reciprocal_rank_values)
    )


    average_similarity = (

        sum(similarity_values)
        / len(similarity_values)

        if similarity_values

        else 0
    )


    average_rerank = (

        sum(rerank_values)
        / len(rerank_values)

        if rerank_values

        else 0
    )


    print("\n")

    print("=" * 60)

    print("FINAL RAG EVALUATION RESULTS")

    print("=" * 60)


    print(
        f"Recall@5           : "
        f"{recall_at_5:.4f}"
    )

    print(
        f"MRR                : "
        f"{mrr:.4f}"
    )

    print(
        f"Average Similarity : "
        f"{average_similarity:.4f}"
    )

    print(
        f"Average Rerank     : "
        f"{average_rerank:.4f}"
    )


    print("=" * 60)

    print("RAG evaluation completed.")

    print("=" * 60)


if __name__ == "__main__":

    main()