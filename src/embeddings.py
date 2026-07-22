import os

# Limit BLAS/OpenMP threads before importing ML libraries
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


from langchain_huggingface import HuggingFaceEmbeddings

def get_embedding_model():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embedding_model


if __name__ == "__main__":

    embeddings = get_embedding_model()

    query = "What is Retrieval-Augmented Generation?"

    vector = embeddings.embed_query(query)

    print(f"Embedding Dimension: {len(vector)}")
    print(vector[:10])
