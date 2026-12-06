import json, re, sys
from rank_bm25 import BM25Okapi
from search import model, col, PREFIX

chunks = json.load(open("data/chunks.json"))
by_id = {c["chunk_id"]: c for c in chunks}

STOP = set("a an and are as at be by do does for from how i in is it of on or the to was what when who why will with you your he his".split())
tok = lambda s: [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]
bm25 = BM25Okapi([tok(c["text"]) for c in chunks])

def hybrid_search(question, k=4, pool=20):
    # 1) dense: meaning
    q = model.encode(PREFIX + question, normalize_embeddings=True).tolist()
    r = col.query(query_embeddings=[q], n_results=pool)
    dense_ids = r["ids"][0]
    dense_scores = [1 - d for d in r["distances"][0]]
    # 2) BM25: keywords
    scores = bm25.get_scores(tok(question))
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:pool]
    bm_ids = [chunks[i]["chunk_id"] for i in order if scores[i] > 0]
    # 3) merge with Reciprocal Rank Fusion
    fused = {}
    for ranking in (dense_ids, bm_ids):
        for rank, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0) + 1 / (60 + rank)
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    # guardrail signal: best similarity among his own words and the fact sheet
    dense_by_id = dict(zip(dense_ids, dense_scores))
    best_primary = max((s for cid, s in dense_by_id.items()
                        if by_id[cid]["kind"] in ("primary", "reference")), default=0.0)
    return {"best_dense": max(dense_scores), "best_primary": best_primary,
            "hits": [by_id[c] for c in top], "dense_top": dense_ids[0]}

if __name__ == "__main__":
    res = hybrid_search(" ".join(sys.argv[1:]))
    print(f"best dense similarity: {res['best_dense']:.2f} (primary/reference: {res['best_primary']:.2f})")
    for c in res["hits"]:
        print(f"- {c['title']} ({c['year']}, {c['kind']}): {c['text'][:110]}")
    print("dense-only #1 was:", by_id[res["dense_top"]]["title"])