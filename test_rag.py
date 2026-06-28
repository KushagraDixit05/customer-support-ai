from rag import RAGPipeline

rag = RAGPipeline()

result = rag.search(
    "What pricing plans do you have?"
)

print(result)