from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb

app = FastAPI()

model = SentenceTransformer('all-MiniLM-L6-v2')

client = chromadb.PersistentClient(path="./db")
collection = client.get_collection("pdf_data")

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3

@app.post("/query")
def query_docs(req: QueryRequest):

    embedding = model.encode(req.query).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=req.top_k
    )

    response = []

    for i in range(len(results['documents'][0])):

        response.append({
            "chunk_text": results['documents'][0][i],
            "page_number": results['metadatas'][0][i]['page'],
            "score": results['distances'][0][i]
        })

    return response