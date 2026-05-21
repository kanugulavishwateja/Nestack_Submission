import fitz
from sentence_transformers import SentenceTransformer
import chromadb

model = SentenceTransformer('all-MiniLM-L6-v2')

client = chromadb.PersistentClient(path="./db")
collection = client.get_or_create_collection("pdf_data")

pdf = fitz.open("sample.pdf")

for page_num in range(len(pdf)):

    text = pdf[page_num].get_text()

    chunks = [text[i:i+500] for i in range(0, len(text), 400)]

    for chunk in chunks:

        embedding = model.encode(chunk).tolist()

        collection.add(
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[{"page": page_num + 1}],
            ids=[f"{page_num}_{hash(chunk)}"]
        )

print("PDF ingestion completed")