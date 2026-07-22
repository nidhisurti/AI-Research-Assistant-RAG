import os

from langchain_chroma import Chroma
from src.embeddings import get_embedding_model


def get_vector_store():
    """
    Load the existing ChromaDB vector database.
    """

    BASE_DIR = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    DB_PATH = os.path.join(BASE_DIR, "chroma_db")

    embedding_model = get_embedding_model()

    vector_db = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embedding_model
    )

    return vector_db


if __name__ == "__main__":

    vector_db = get_vector_store()

    print("=" * 60)
    print("Research Assistant - Semantic Search")
    print("=" * 60)

    while True:

        query = input("\nAsk a question (type exit to quit): ")

        if query.lower() == "exit":
            print("Goodbye!")
            break

        results = vector_db.similarity_search(
            query,
            k=3
        )

        print("\nTop 3 Relevant Chunks")
        print("=" * 60)

        for i, doc in enumerate(results, start=1):

            print(f"\nChunk {i}\n")

            print(doc.page_content[:700])

            print("\n" + "-" * 60)