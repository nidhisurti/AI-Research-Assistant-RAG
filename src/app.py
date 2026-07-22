from langchain_ollama import ChatOllama
from rag import get_vector_store


def main():

    print("=" * 60)
    print("Research Assistant RAG System (Ollama + Qwen)")
    print("=" * 60)

    # Load vector database
    vector_db = get_vector_store()

    # Load local LLM
    llm = ChatOllama(
        model="qwen2.5:0.5b",
        temperature=0
    )

    while True:

        query = input("\nAsk a question (type exit to quit): ")

        if query.lower() == "exit":
            print("Goodbye!")
            break

        # Retrieve top 3 relevant chunks
        docs = vector_db.similarity_search(
            query,
            k=3
        )

        # Combine retrieved chunks into one context
        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
You are an AI Research Assistant.

Use ONLY the information provided in the context below.

If the answer is not available in the context, reply:
"I could not find the answer in the provided document."

Context:
{context}

Question:
{query}

Answer:
"""

        try:
            response = llm.invoke(prompt)

            print("\n" + "=" * 60)
            print("Answer:\n")
            print(response.content)
            print("=" * 60)

        except Exception as e:
            print("\nError:")
            print(e)


if __name__ == "__main__":
    main()