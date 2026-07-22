import os

from langchain_chroma import Chroma

from loader import load_documents
from splitter import split_documents
from embeddings import get_embedding_model


def create_vector_store():

    # Project root directory
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    DATA_PATH = os.path.join(BASE_DIR, "data", "papers")
    DB_PATH = os.path.join(BASE_DIR, "chroma_db")

    print("Loading PDF...")
    documents = load_documents(DATA_PATH)

    print("Splitting into chunks...")
    chunks = split_documents(documents)

    print(f"Total Chunks: {len(chunks)}")

    embedding_model = get_embedding_model()

    print("Creating Chroma Database...")

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=DB_PATH
    )

    print("Vector Database Created Successfully!")

    return vector_db


if __name__ == "__main__":
    create_vector_store()