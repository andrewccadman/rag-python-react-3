import hashlib
import os
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote

import numpy as np
from openai import OpenAI
from pypdf import PdfReader

from .vector_store import InMemoryVectorStore, VectorRecord

class RAGService:
    def __init__(self):
        self.pdf_root = Path(os.getenv('PDF_ROOT', './data/pdfs'))
        self.embedding_model = os.getenv('EMBEDDING_MODEL', 'text-embedding-ada-002')
        self.chat_model = os.getenv('CHAT_MODEL', 'gpt-4o')
        self.chunk_size = int(os.getenv('CHUNK_SIZE', '1200'))
        self.chunk_overlap = int(os.getenv('CHUNK_OVERLAP', '200'))
        self.top_k = int(os.getenv('TOP_K', '5'))
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.store = InMemoryVectorStore()
        self.indexed_files: Dict[str, str] = {}

    def list_pdfs(self) -> List[Path]:
        self.pdf_root.mkdir(parents=True, exist_ok=True)
        return sorted(self.pdf_root.rglob('*.pdf'))

    def file_hash(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open('rb') as file_obj:
            for block in iter(lambda: file_obj.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()

    def extract_pdf_pages(self, path: Path) -> List[Dict[str, object]]:
        reader = PdfReader(str(path))
        pages = []
        for index, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ''
            text = ' '.join(text.split())
            if text:
                pages.append({'page': index, 'text': text})
        return pages

    def chunk_text(self, text: str) -> List[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end == len(text):
                break
            start = max(0, end - self.chunk_overlap)
        return chunks

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        response = self.client.embeddings.create(model=self.embedding_model, input=texts)
        return [item.embedding for item in response.data]

    def source_url(self, relative_source: str, page: object) -> str:
        return '/source?path=' + quote(relative_source) + '#page=' + str(page)

    def ingest(self, reset: bool = False) -> Dict[str, object]:
        if reset:
            self.store.clear()
            self.indexed_files.clear()
        files = self.list_pdfs()
        records = []
        indexed = 0
        skipped = 0
        for pdf_path in files:
            digest = self.file_hash(pdf_path)
            key = str(pdf_path.resolve())
            if self.indexed_files.get(key) == digest:
                skipped += 1
                continue
            pages = self.extract_pdf_pages(pdf_path)
            chunk_rows = []
            for page in pages:
                for chunk_index, chunk in enumerate(self.chunk_text(str(page['text']))):
                    chunk_rows.append({'page': page['page'], 'chunk_index': chunk_index, 'text': chunk})
            embeddings = self.embed_texts([row['text'] for row in chunk_rows])
            for row, embedding in zip(chunk_rows, embeddings):
                relative_source = str(pdf_path.relative_to(self.pdf_root))
                raw_id = key + '::' + str(row['page']) + '::' + str(row['chunk_index']) + '::' + digest
                records.append(VectorRecord(
                    id=hashlib.sha256(raw_id.encode('utf-8')).hexdigest(),
                    text=row['text'],
                    embedding=np.array(embedding, dtype=np.float32),
                    metadata={
                        'source': relative_source,
                        'page': row['page'],
                        'chunk_index': row['chunk_index'],
                        'source_url': self.source_url(relative_source, row['page']),
                    },
                ))
            self.indexed_files[key] = digest
            indexed += 1
        self.store.upsert(records)
        return {
            'pdf_root': str(self.pdf_root),
            'pdf_files_found': len(files),
            'files_indexed': indexed,
            'files_skipped': skipped,
            'chunks_added': len(records),
            'chunks_in_memory': self.store.count(),
        }

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[Dict[str, object]]:
        query_embedding = self.embed_texts([question])[0]
        return self.store.search(query_embedding, top_k or self.top_k)

    def build_messages(self, question: str, hits: List[Dict[str, object]]) -> List[Dict[str, str]]:
        context_parts = []
        for index, hit in enumerate(hits, start=1):
            meta = hit['metadata']
            source = str(meta.get('source', 'unknown'))
            page = str(meta.get('page', '?'))
            context_parts.append('[' + str(index) + '] ' + source + ' page ' + page + ' ' + str(hit['text']))
        context = ''.join(context_parts)
        system = 'You are a RAG assistant. Answer only from the supplied context. If the answer is not in the context, say you do not know. Cite sources inline using bracket numbers like [1]. The application will turn those bracket citations into links.'
        user = 'Context:' + context + 'Question: ' + question
        return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]

    def chat(self, question: str, top_k: Optional[int] = None) -> Dict[str, object]:
        hits = self.retrieve(question, top_k)
        response = self.client.chat.completions.create(
            model=self.chat_model,
            messages=self.build_messages(question, hits),
            temperature=0.1,
        )
        return {'answer': response.choices[0].message.content, 'sources': hits, 'model': self.chat_model}
