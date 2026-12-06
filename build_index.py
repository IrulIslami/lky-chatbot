import json
import chromadb
from sentence_transformers import SentenceTransformer

chunks = json.load(open("data/chunks.json"))
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

texts = [c["text"] for c in chunks]
vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

client = chromadb.PersistentClient(path="chroma_db")
try:
    client.delete_collection("lky")          # rebuild from scratch each run
except Exception:
    pass
col = client.create_collection("lky", metadata={"hnsw:space": "cosine"})
col.add(
    ids=[c["chunk_id"] for c in chunks],
    embeddings=vecs.tolist(),
    documents=texts,
    metadatas=[{k: c[k] for k in ("filename", "title", "year", "kind", "note")} for c in chunks],
)
print("Indexed", col.count(), "chunks")