import os
import json
import pdfplumber
import sqlite3
from glob import glob

data_dir = os.path.join(os.path.dirname(__file__), '../data')
db_path = os.path.join(os.path.dirname(__file__), '../db/chunks.db')
sources_path = os.path.join(data_dir, 'sources.json')

# Load sources
with open(sources_path, 'r', encoding='utf-8') as f:
    sources = json.load(f)

# Connect to SQLite
conn = sqlite3.connect(db_path)
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    doc_id TEXT,
    chunk_idx INTEGER,
    text TEXT
)''')

# Ingest PDFs and chunk
pdf_files = glob(os.path.join(data_dir, '*.pdf'))
for pdf_path in pdf_files:
    doc_id = os.path.basename(pdf_path)
    with pdfplumber.open(pdf_path) as pdf:
        chunk_idx = 0
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 50]
                for para in paragraphs:
                    c.execute('INSERT INTO chunks (doc_id, chunk_idx, text) VALUES (?, ?, ?)',
                              (doc_id, chunk_idx, para))
                    chunk_idx += 1
conn.commit()
conn.close()
print('Ingestion and chunking complete.')
