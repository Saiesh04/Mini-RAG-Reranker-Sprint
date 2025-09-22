import os
import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

DB_PATH = os.path.join(os.path.dirname(__file__), '../db/chunks.db')
INDEX_PATH = os.path.join(os.path.dirname(__file__), '../db/faiss.index')
EMBEDDINGS_PATH = os.path.join(os.path.dirname(__file__), '../db/embeddings.npy')

model = SentenceTransformer('all-MiniLM-L6-v2')

conn = sqlite3.connect(DB_PATH)
c = conn.cursor()
c.execute('SELECT id, text FROM chunks')
rows = c.fetchall()
chunk_ids = [row[0] for row in rows]
texts = [row[1] for row in rows]

embeddings = model.encode(texts, show_progress_bar=True, batch_size=32, normalize_embeddings=True)
np.save(EMBEDDINGS_PATH, embeddings)

index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)
faiss.write_index(index, INDEX_PATH)

print(f'Indexed {len(texts)} chunks.')
conn.close()
