# 📚 Mini RAG Chatbot with Gemini & ChromaDB

A simple Retrieval-Augmented Generation (RAG) application built using **Google Gemini Embeddings**, **Gemini 2.5 Flash**, and **ChromaDB**. The project ingests a PDF, converts its contents into vector embeddings, stores them in a vector database, retrieves relevant chunks based on a user query, and generates context-aware answers.

## 🚀 Features

* PDF text extraction using PyPDF
* Automatic text chunking with overlap
* Embedding generation using Gemini Embedding API
* Persistent vector storage using ChromaDB
* Semantic similarity search with cosine distance
* Context-aware question answering using Gemini 2.5 Flash
* Local vector database persistence

---

## 🛠️ Tech Stack

* Python
* Google Gemini API

  * `gemini-embedding-001`
  * `gemini-2.5-flash`
* ChromaDB
* NumPy
* PyPDF

---

## 📂 Project Structure

```text
.
├── chroma_db_storage/
├── rich-dad-poor-dad.pdf
├── main.py
├── requirements.txt
└── README.md
```

---

## ⚙️ How It Works

### 1. PDF Processing

The PDF is loaded page by page using `PyPDF`.

```python
reader = PdfReader("rich-dad-poor-dad.pdf")
```

---

### 2. Text Chunking

Large text is split into smaller chunks for efficient retrieval.

```python
chunk_size = 1000
chunk_overlap = 200
```

Example:

```text
Chunk 1: Characters 0-1000
Chunk 2: Characters 800-1800
Chunk 3: Characters 1600-2600
```

The overlap helps preserve context between chunks.

---

### 3. Embedding Generation

Each chunk is converted into a dense vector representation using:

```python
gemini-embedding-001
```

These embeddings capture semantic meaning rather than exact keywords.

---

### 4. Vector Storage

Embeddings and corresponding text chunks are stored in ChromaDB.

```python
collection.add(
    ids=...,
    documents=...,
    embeddings=...
)
```

The collection uses cosine similarity for retrieval.

---

### 5. Semantic Search

When a user asks a question:

1. The query is embedded.
2. ChromaDB finds the most similar chunks.
3. Top-k chunks are returned as context.

```python
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)
```

---

### 6. Answer Generation

Retrieved chunks are supplied to Gemini 2.5 Flash as context.

```python
chat = client.chats.create(
    model="gemini-2.5-flash"
)
```

The model is instructed to answer only using the retrieved information.

---

## 📸 Example

### User Query

```text
What does Robert Kiyosaki say about assets and liabilities?
```

### Retrieved Chunks

```text
Chunk 1 ...
Chunk 2 ...
Chunk 3 ...
```

### Gemini Response

```text
According to the book, assets put money in your pocket,
while liabilities take money out of your pocket...
```

---

## 🔧 Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/mini-rag-chatbot.git
cd mini-rag-chatbot
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Set your Gemini API Key:

```python
client = genai.Client(api_key="YOUR_API_KEY")
```

Run the project:

```bash
python main.py
```

---

## 📈 Future Improvements

* Metadata filtering
* Better chunking strategies
* Streamlit web interface
* Conversational memory
* Source citations
* Hybrid search (keyword + semantic)
* Multi-PDF support
* FAISS backend support
* Reranking of retrieved chunks

---

## 🎯 Learning Outcomes

This project helped in understanding:

* Embeddings
* Vector Databases
* Semantic Search
* Retrieval-Augmented Generation (RAG)
* Context Injection
* Prompt Engineering
* ChromaDB
* Gemini API Integration

---

## ⚠️ Disclaimer

This is an educational project created for learning the fundamentals of Retrieval-Augmented Generation (RAG). It is not optimized for production-scale deployments.

---

## 📜 License

MIT License
