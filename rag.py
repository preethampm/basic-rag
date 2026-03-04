# get the data
# structure based chunking
# convert the chunks into embeddings
# store the embeddings in a vector database
# use an ai model and give access to the database
# user query input
# convert the query into embeddings
# match the embeddings in a vector database
# retrieve important contextually information
# pass the info for context to the ai model
# let the ai model generate the ans
# show the ans to the 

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

embeddings = []

# for model in client.models.list():
#     print(model.name)

for i in range(len(chunks)):
    result = client.models.embed_content( model="gemini-embedding-001", contents=chunks[i])
    embeddings.append(result.embeddings[0].values) # type: ignore

# print(f"Number of embeddings: {len(embeddings)}")
# print(f"Embedding size: {len(embeddings[0])}")


embedding_matrix = np.array(embeddings, dtype="float32")

dimension = embedding_matrix.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embedding_matrix) # type: ignore

print(f"Vectors stored in index: {index.ntotal}")