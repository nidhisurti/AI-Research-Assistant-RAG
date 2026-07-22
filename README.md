# 📚 AI Research Assistant using Retrieval-Augmented Generation (RAG)

##  Overview

AI Research Assistant is an end-to-end Retrieval-Augmented Generation (RAG) application that enables users to ask natural language questions about research papers. The system retrieves the most relevant sections from a document using semantic search and generates context-aware answers using a local Large Language Model (LLM).

---

##  Features

-  Load research papers in PDF format
-  Split documents into semantic chunks
-  Generate embeddings using HuggingFace
-  Store embeddings in ChromaDB
-  Perform semantic similarity search
-  Generate answers using Ollama (Qwen)
-  Interactive Streamlit web interface
-  Display retrieved document chunks

---

##  Tech Stack

- Python
- LangChain
- HuggingFace Embeddings
- ChromaDB
- Ollama
- Qwen 2.5
- Streamlit
- PyMuPDF

---

##  Project Architecture

```text
User Question
      │
      ▼
HuggingFace Embeddings
      │
      ▼
ChromaDB Vector Database
      │
      ▼
Top Relevant Chunks
      │
      ▼
Ollama (Qwen 2.5)
      │
      ▼
Generated Answer
```

---

##  Project Structure

```text
AI-Research-Assistant-RAG
│
├── data/
│
├── chroma_db/
│
├── src/
│   ├── loader.py
│   ├── splitter.py
│   ├── embeddings.py
│   ├── vectorstore.py
│   ├── rag.py
│   └── app.py
│
├── streamlit_app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

##  Installation

Clone the repository:

```bash
git clone https://github.com/nidhisurti/AI-Research-Assistant-RAG.git
```

Move into the project:

```bash
cd AI-Research-Assistant-RAG
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install and start Ollama.

Download the model:

```bash
ollama pull qwen2.5:0.5b
```

Run the Streamlit application:

```bash
streamlit run streamlit_app.py
```

---

##  Example

Question

> What is Retrieval-Augmented Generation?

Answer

The application retrieves the most relevant chunks from the research paper and generates a context-aware response using the local LLM.

---

# Future Improvements

- Upload multiple PDFs
- Chat history
- Source citations with page numbers
- Docker support
- Cloud deployment
- Hybrid retrieval
- Reranking
- Conversation memory

---
## Screenshots

### Home

<img width="1917" height="836" alt="image" src="https://github.com/user-attachments/assets/8fbbf613-0464-4d90-a5bc-5d430c7339bf" />


### Answer

<img width="1917" height="847" alt="image" src="https://github.com/user-attachments/assets/b9e0c457-15e0-4471-a8e9-9a973e19c66c" />



##  Author

Nidhi Surti

GitHub: https://github.com/nidhisurti
