from backend.rag_pipeline import RAGPipeline


def main():

    print("=" * 70)
    print("       MEDICAL DIAGNOSIS ASSISTANT - RAG")
    print("=" * 70)

    # Load RAG pipeline
    print("\nLoading RAG pipeline...")
    rag = RAGPipeline()

    print("\nRAG system is ready!")
    print("Type your medical question below.")
    print("Type 'exit' to stop the program.")

    while True:

        print("\n" + "=" * 70)

        question = input("USER QUESTION: ").strip()

        # Exit option
        if question.lower() == "exit":
            print("\nExiting Medical Diagnosis Assistant...")
            break

        # Empty question
        if not question:
            print("Please enter a question.")
            continue

        # Ask RAG
        try:

            result = rag.ask(
                question,
                top_k=5
            )

            print("\n" + "=" * 70)
            print("GENERATED ANSWER")
            print("=" * 70)

            print(result["answer"])

            print("\n" + "=" * 70)
            print("SOURCES")
            print("=" * 70)

            for source in result["sources"]:

                print(
                    f"Source: {source['source']} | "
                    f"Page: {source['page']} | "
                    f"Similarity: {source['similarity']:.4f}"
                )

        except Exception as e:

            print("\nError:", e)


if __name__ == "__main__":
    main()