import os
import sqlite3
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DB_PATH = os.path.join(os.path.dirname(__file__), '../db/chunks.db')
INDEX_PATH = os.path.join(os.path.dirname(__file__), '../db/faiss.index')
EMBEDDINGS_PATH = os.path.join(os.path.dirname(__file__), '../db/embeddings.npy')

model = SentenceTransformer('all-MiniLM-L6-v2')

conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

def hybrid_search(query, k=5, alpha=0.5):
    index = faiss.read_index(INDEX_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)
    c.execute('SELECT id, doc_id, chunk_idx, text FROM chunks')
    rows = c.fetchall()
    chunk_ids = [row[0] for row in rows]
    texts = [row[3] for row in rows]
    query_emb = model.encode([query], normalize_embeddings=True)
    scores, idxs = index.search(query_emb, k*2)
    # BM25/FTS5 keyword score
    c.execute('CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content="chunks", content_rowid="id")')
    c.execute('INSERT OR IGNORE INTO chunks_fts(rowid, text) SELECT id, text FROM chunks')
    c.execute('SELECT rowid, bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH ?', (query,))
    bm25_scores = dict(c.fetchall())
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        chunk_id = chunk_ids[idx]
        bm25 = bm25_scores.get(chunk_id, 0)
        hybrid = alpha * float(score) + (1-alpha) * bm25
        result = {
            'score': float(score),
            'bm25': bm25,
            'hybrid': hybrid,
            'chunk_id': chunk_id,
            'doc_id': rows[idx][1],
            'chunk_idx': rows[idx][2],
            'text': texts[idx]
        }
        results.append(result)
    results.sort(key=lambda x: x['hybrid'], reverse=True)
    return results[:k]

if __name__ == '__main__':
    q = input('Enter your query: ')
    results = hybrid_search(q, k=5)
    for r in results:
        print(f"Hybrid: {r['hybrid']:.3f} | Cosine: {r['score']:.3f} | BM25: {r['bm25']:.3f} | Doc: {r['doc_id']} | Chunk: {r['chunk_idx']}\n{r['text']}\n---")
