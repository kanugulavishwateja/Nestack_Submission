# PDF Vectorisation Pipeline

## Tech Stack
- Python
- FastAPI
- ChromaDB
- Sentence Transformers

## Chunking Strategy
Chunk size: 500 characters
Overlap: 100 characters

Reason:
This improves semantic retrieval and preserves context between chunks.

## Embedding Model
Used all-MiniLM-L6-v2 because it is lightweight and fast.

## Vector Database
Used ChromaDB for local vector storage.

## Run Instructions

Install packages:

pip install -r requirements.txt

Run ingestion:

python ingest.py

Run server:

uvicorn app:app --reload