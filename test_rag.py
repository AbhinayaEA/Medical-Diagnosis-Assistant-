from backend.rag_pipeline import RAGPipeline

rag = RAGPipeline()

question = "What are common symptoms of diabetes?"

results = rag.retrieve(question, top_k=3)

print("\nRetrieved Documents:\n")

for i, result in enumerate(results, start=1):
    print("=" * 60)
    print("Result:", i)
    print("Source:", result["source"])
    print("Page:", result["page"])
    print("Similarity:", result["score"])
    print("Text:", result["text"])