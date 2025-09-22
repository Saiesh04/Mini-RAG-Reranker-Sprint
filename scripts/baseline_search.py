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

def search(query, k=5):
    index = faiss.read_index(INDEX_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)
    c.execute('SELECT id, doc_id, chunk_idx, text FROM chunks')
    rows = c.fetchall()
    chunk_ids = [row[0] for row in rows]
    texts = [row[3] for row in rows]
    query_emb = model.encode([query], normalize_embeddings=True)
    scores, idxs = index.search(query_emb, k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        result = {
            'score': float(score),
            'chunk_id': chunk_ids[idx],
            'doc_id': rows[idx][1],
            'chunk_idx': rows[idx][2],
            'text': texts[idx]
        }
        results.append(result)
    return results

if __name__ == '__main__':
    q = input('Enter your query: ')
    results = search(q, k=5)
    for r in results:
        print(f"Score: {r['score']:.3f} | Doc: {r['doc_id']} | Chunk: {r['chunk_idx']}\n{r['text']}\n---")
