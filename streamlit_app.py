import streamlit as st
from langchain_ollama import ChatOllama
from src.rag import get_vector_store

st.set_page_config(
    page_title="Research Assistant RAG",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Research Assistant")
st.write("Ask questions about your research paper.")

# Load vector database
@st.cache_resource
def load_vector_db():
    return get_vector_store()

vector_db = load_vector_db()

# Load LLM
@st.cache_resource
def load_llm():
    return ChatOllama(
        model="qwen2.5:0.5b",
        temperature=0
    )

llm = load_llm()

query = st.text_input("Ask your question:")

if st.button("Ask"):

    if query:

        docs = vector_db.similarity_search(query, k=3)

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
You are an AI Research Assistant.

Answer ONLY using the provided context.

If the answer is not found,
say:
"I could not find the answer in the document."

Context:
{context}

Question:
{query}

Answer:
"""

        response = llm.invoke(prompt)

        st.subheader("Answer")

        st.write(response.content)

        with st.expander("Retrieved Chunks"):

            for i, doc in enumerate(docs, start=1):
                st.markdown(f"### Chunk {i}")
                st.write(doc.page_content)