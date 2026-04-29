import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .rag import RAGService

app = FastAPI(title='PDF RAG API', version='1.1.0')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)
rag_service = RAGService()

class ChatRequest(BaseModel):
    question: str
    top_k: Optional[int] = None

@app.get('/health')
def health():
    return {'ok': True, 'chunks_in_memory': rag_service.store.count()}

@app.get('/pdfs')
def pdfs():
    files = [str(path.relative_to(rag_service.pdf_root)) for path in rag_service.list_pdfs()]
    return {'pdf_root': str(rag_service.pdf_root), 'files': files}

@app.get('/source')
def source(path: str = Query(..., description='Relative path under PDF_ROOT')):
    pdf_root = rag_service.pdf_root.resolve()
    target_path = (pdf_root / path).resolve()
    if not str(target_path).startswith(str(pdf_root)):
        raise HTTPException(status_code=400, detail='Invalid source path')
    if not target_path.exists() or target_path.suffix.lower() != '.pdf':
        raise HTTPException(status_code=404, detail='Source PDF not found')
    return FileResponse(str(target_path), media_type='application/pdf', filename=target_path.name)

@app.post('/ingest')
def ingest(reset: bool = False):
    if not os.getenv('OPENAI_API_KEY'):
        raise HTTPException(status_code=400, detail='OPENAI_API_KEY is not set')
    return rag_service.ingest(reset=reset)

@app.post('/upload')
async def upload_pdf(file: UploadFile = File(...), subfolder: str = 'uploads'):
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail='Only PDF files are supported')
    target_dir = rag_service.pdf_root / subfolder
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / Path(file.filename).name
    target_path.write_bytes(await file.read())
    return {'saved_to': str(target_path.relative_to(rag_service.pdf_root))}

@app.post('/chat')
def chat(request: ChatRequest):
    if rag_service.store.count() == 0:
        raise HTTPException(status_code=400, detail='No vectors in memory. Call /ingest first.')
    return rag_service.chat(request.question, request.top_k)
