from google import genai
from google.genai import types
import chromadb
import numpy as np
from pypdf import PdfReader
import os

# Initialize the GenAI Client
client = genai.Client(api_key='AIzaSyCtoQ1Rb1udmZ0pOIdbbr9z0Y7tSnAx2y4')
vector_db = chromadb.PersistentClient("./chroma_db_storage")

collection = vector_db.get_or_create_collection(
    name="Vector_DataBase",
    metadata={"hnsw:space": "cosine"}
)

# chunking
def create_chunk(raw_text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    chunks = []
    start = 0
    while start < len(raw_text):
        end = start + chunk_size
        chunks.append(raw_text[start:end])
        start += chunk_size - chunk_overlap
    return chunks

def create_embeddings(chunks: list[str]) -> list[list[float]]:
    # Handle single string parameters gracefully
    if isinstance(chunks, str):
        chunks = [chunks]
        
    all_embeddings = []
    BATCH_SIZE = 100
    
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        resp = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch
        )
        vectors = [e.values for e in resp.embeddings]
        all_embeddings.extend(vectors)
        
    return all_embeddings

# reading pdf to create embeddings
chunks = []
reader = PdfReader("rich-dad-poor-dad.pdf")
for i, page in enumerate(reader.pages):
    text = page.extract_text()
    if text and i < 30:
        chunks += create_chunk(text)
    elif i >= 30:
        break

embeddings = create_embeddings(chunks)

collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings
)

# FIXED: Now safely unpacks the nested structure from ChromaDB
def create_context(query_result: dict) -> str:
    if not query_result or not query_result.get('documents') or not query_result['documents'][0]:
        return "No relevant context found"
        
    context_parts = []
    documents = query_result['documents'][0] # Grab the actual list of matching string chunks
    
    for i, doc in enumerate(documents):
        context_parts.append(f"--Chunk {i+1}--\n{doc}\n")

    return "\n".join(context_parts)

query = input("Enter what do you wanna know from the book: ")
query_embedding = create_embeddings(query)[0]

# FIXED: Wrapped query_embedding inside an outer list to fit Chroma's schema shape
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)
prompt = create_context(results)

# Create the persistent chat session
turn_instruction = (
    "Answer the user's current question using ONLY the provided facts "
    "in the context section below. If the context doesn't contain the answer, "
    "rely gracefully on the prior chat history or say 'I don't know'.\n\n"
    f"### CURRENT RETRIEVED CONTEXT:\n{prompt}"
)

chat = client.chats.create(
    model='gemini-2.5-flash',
    config=types.GenerateContentConfig(
        system_instruction=turn_instruction,
        temperature=0.34
    )
)

response = chat.send_message(message=query)
print("\nGemini Response:")
print(response.text)