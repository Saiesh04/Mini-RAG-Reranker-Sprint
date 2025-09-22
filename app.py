import re
import os
import sqlite3
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import json

DB_PATH = os.path.join(os.path.dirname(__file__), 'db/chunks.db')
INDEX_PATH = os.path.join(os.path.dirname(__file__), 'db/faiss.index')
EMBEDDINGS_PATH = os.path.join(os.path.dirname(__file__), 'db/embeddings.npy')
SOURCES_PATH = os.path.join(os.path.dirname(__file__), 'data/sources.json')

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
app = FastAPI()

class AskRequest(BaseModel):
    q: str
    k: int = 3
    mode: str = 'hybrid'  # 'baseline' or 'hybrid'

class Context(BaseModel):
    score: float
    chunk_id: int
    doc_id: str
    chunk_idx: int
    text: str
    link: Optional[str] = None

class AskResponse(BaseModel):
    answer: Optional[str]
    contexts: List[Context]
    reranker_used: bool

# Load sources
with open(SOURCES_PATH, 'r', encoding='utf-8') as f:
    sources_list = json.load(f)
    sources = {s['title']: s for s in sources_list}

# Build a simple matcher from filenames to source entries by normalizing titles
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

_title_norm_map = { _norm(s['title']): s for s in sources_list }

def find_source_for_docid(doc_id: str):
    base = os.path.splitext(os.path.basename(doc_id))[0]
    n = _norm(base)
    # exact normalized match
    if n in _title_norm_map:
        return _title_norm_map[n]
    # fallback: substring containment either way
    for tn, src in _title_norm_map.items():
        if n in tn or tn in n:
            return src
    return None

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
c = conn.cursor()

THRESHOLD = 0.35  # tune as needed

def baseline_search(query, k=3):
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

def hybrid_search(query, k=3, alpha=0.5):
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
    # Sanitize query for FTS5 MATCH: keep only letters/numbers/spaces
    safe_query = re.sub(r'[^A-Za-z0-9\s]', ' ', query)
    safe_query = re.sub(r'\s+', ' ', safe_query).strip()
    c.execute(f'SELECT rowid, bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH "{safe_query}"')
    bm25_scores = dict(c.fetchall())
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        chunk_id = chunk_ids[idx]
        bm25 = bm25_scores.get(chunk_id, 0)
        # In SQLite FTS5, bm25() returns smaller-is-better; invert so higher is better
        bm25_inv = -float(bm25) if bm25 is not None else 0.0
        hybrid = alpha * float(score) + (1 - alpha) * bm25_inv
        result = {
            'score': float(score),
            'bm25': float(bm25) if bm25 is not None else 0.0,
            'hybrid': hybrid,
            'chunk_id': chunk_id,
            'doc_id': rows[idx][1],
            'chunk_idx': rows[idx][2],
            'text': texts[idx]
        }
        results.append(result)
    results.sort(key=lambda x: x['hybrid'], reverse=True)
    return results[:k]

@app.post('/ask', response_model=AskResponse)
def ask(request: AskRequest):
    mode = request.mode
    k = request.k
    q = request.q
    if mode == 'baseline':
        results = baseline_search(q, k)
        reranker_used = False
    else:
        results = hybrid_search(q, k)
        reranker_used = True
    # Threshold for abstaining
    if not results or results[0]['score'] < THRESHOLD:
        return AskResponse(answer=None, contexts=[], reranker_used=reranker_used)
    # Compose answer from top chunk
    top = results[0]
    # Try to match chunk doc_id to a source title
    doc_info = find_source_for_docid(top['doc_id'])
    link = doc_info.get('url') if doc_info else None
    citation = doc_info.get('title') if doc_info else top['doc_id']
    answer = f"{top['text']}\n(Citation: {citation})"
    contexts = []
    for r in results:
        doc_info_r = find_source_for_docid(r['doc_id'])
        link_r = doc_info_r.get('url') if doc_info_r else None
        contexts.append(Context(score=r['score'], chunk_id=r['chunk_id'], doc_id=r['doc_id'], chunk_idx=r['chunk_idx'], text=r['text'], link=link_r))
    return AskResponse(answer=answer, contexts=contexts, reranker_used=reranker_used)

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)
