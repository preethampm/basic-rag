import os
from dotenv import load_dotenv
from google import genai
import numpy as np
import faiss

load_dotenv(".env")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

with open("document.txt", "r", encoding="utf-8") as f:
    document = f.read()

chunks = document.split("\n\n")

if os.path.exists("index.faiss") and os.path.exists("chunks.txt"):
    index = faiss.read_index("index.faiss")
    with open("chunks.txt", "r", encoding="utf-8") as f:
        chunks = f.read().split("\n---\n")
    print("Loaded from disk")
else:
    result = client.models.embed_content( model="gemini-embedding-001", contents=chunks)
    embeddings = [e.values for e in result.embeddings]

    embedding_matrix = np.array(embeddings, dtype="float32")
    dimension = embedding_matrix.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embedding_matrix)

    faiss.write_index(index, "index.faiss")
    with open("chunks.txt", "w", encoding="utf-8") as f:
        f.write("\n---\n".join(chunks))
    print("Generated and saved to disk")

query = input("Ask a question: ")

query_result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=query
)
query_embedding = np.array(query_result.embeddings[0].values, dtype="float32").reshape(1, -1)

distances, indices = index.search(query_embedding, k=3)

retrieved_chunks = [chunks[i] for i in indices[0]]
context = "\n\n".join(retrieved_chunks)

prompt = f"""You are a helpful assistant. Use the following context to answer the question.
Only use the information provided in the context to answer. If the answer is not in the context, say you don't know.

Context:
{context}

Question:
{query}

Answer:"""

model = client.chats.create(model="gemini-flash-latest")
response = model.send_message(prompt)
print(response.text)