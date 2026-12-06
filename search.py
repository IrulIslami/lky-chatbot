import sys
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
col = chromadb.PersistentClient(path="chroma_db").get_collection("lky")
PREFIX = "Represent this sentence for searching relevant passages: "  # BGE convention for queries

def search(question, k=4):
    q = model.encode(PREFIX + question, normalize_embeddings=True).tolist()
    r = col.query(query_embeddings=[q], n_results=k)
    return [(1 - d, m, t) for d, m, t in zip(r["distances"][0], r["metadatas"][0], r["documents"][0])]

if __name__ == "__main__":
    for score, meta, text in search(" ".join(sys.argv[1:])):
        print(f"{score:.2f} | {meta['title']} ({meta['year']}, {meta['kind']})\n    {text[:160]}\n")