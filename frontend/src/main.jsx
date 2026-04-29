import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Send, Database, Upload, RefreshCcw } from 'lucide-react';
import './style.css';

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

function sourceHref(sourceUrl) {
  if (!sourceUrl) return '#';
  return API_BASE + sourceUrl;
}

function LinkedAnswer({ content, sources }) {
  const parts = String(content).split(/(\[\d+\])/g);
  return <>{parts.map((part, index) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (!match) return <React.Fragment key={index}>{part}</React.Fragment>;
    const sourceIndex = Number(match[1]) - 1;
    const source = sources?.[sourceIndex];
    if (!source) return <React.Fragment key={index}>{part}</React.Fragment>;
    return <a key={index} className="citation-link" href={sourceHref(source.metadata.source_url)} target="_blank" rel="noreferrer">{part}</a>;
  })}</>;
}

function App() {
  const [messages, setMessages] = useState([{ role: 'assistant', content: 'Drop PDFs into backend/data/pdfs, click Re-index, then ask a question.', sources: [] }]);
  const [question, setQuestion] = useState('');
  const [status, setStatus] = useState(null);
  const [busy, setBusy] = useState(false);
  const [sources, setSources] = useState([]);

  async function refreshHealth() {
    const res = await fetch(API_BASE + '/health');
    setStatus(await res.json());
  }

  async function ingest() {
    setBusy(true);
    try {
      const res = await fetch(API_BASE + '/ingest?reset=true', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Indexing failed');
      setStatus({ ok: res.ok, chunks_in_memory: data.chunks_in_memory, ingest: data });
      setMessages(prev => [...prev, { role: 'assistant', content: 'Index refreshed. Chunks in memory: ' + data.chunks_in_memory, sources: [] }]);
    } catch (err) {
      setMessages(prev => [...prev, { role: 'assistant', content: 'Indexing failed: ' + err.message, sources: [] }]);
    }
    setBusy(false);
  }

  async function uploadFile(event) {
    const file = event.target.files[0];
    if (!file) return;
    const form = new FormData();
    form.append('file', file);
    setBusy(true);
    try {
      const res = await fetch(API_BASE + '/upload', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Upload failed');
      setMessages(prev => [...prev, { role: 'assistant', content: 'Uploaded: ' + data.saved_to + '. Click Re-index to embed it.', sources: [] }]);
    } catch (err) {
      setMessages(prev => [...prev, { role: 'assistant', content: 'Upload failed: ' + err.message, sources: [] }]);
    }
    setBusy(false);
  }

  async function sendQuestion(event) {
    event.preventDefault();
    if (!question.trim()) return;
    const nextQuestion = question.trim();
    setQuestion('');
    setMessages(prev => [...prev, { role: 'user', content: nextQuestion, sources: [] }]);
    setBusy(true);
    try {
      const res = await fetch(API_BASE + '/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: nextQuestion, top_k: 5 })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Chat request failed');
      setMessages(prev => [...prev, { role: 'assistant', content: data.answer, sources: data.sources || [] }]);
      setSources(data.sources || []);
    } catch (err) {
      setMessages(prev => [...prev, { role: 'assistant', content: 'Chat failed: ' + err.message, sources: [] }]);
    }
    setBusy(false);
  }

  useEffect(() => { refreshHealth(); }, []);

  return <main className="page"><section className="shell"><aside className="side-panel"><h1>PDF RAG</h1><p>Recursive PDF ingestion, in-memory vector search, OpenAI embeddings, and GPT-4o answers.</p><button onClick={ingest} disabled={busy}><RefreshCcw size={16}/> Re-index PDFs</button><label className="upload"><Upload size={16}/> Upload PDF<input type="file" accept="application/pdf" onChange={uploadFile}/></label><div className="status"><Database size={16}/> {status ? status.chunks_in_memory + ' chunks in memory' : 'Checking...'}</div>{status?.ingest && <pre>{JSON.stringify(status.ingest, null, 2)}</pre>}</aside><section className="chat-card"><div className="messages">{messages.map((msg, i) => <div key={i} className={'message ' + msg.role}>{msg.role === 'assistant' ? <LinkedAnswer content={msg.content} sources={msg.sources} /> : msg.content}</div>)}{busy && <div className="message assistant">Working...</div>}</div><form className="composer" onSubmit={sendQuestion}><input value={question} onChange={e => setQuestion(e.target.value)} placeholder="Ask about your PDFs..." /><button disabled={busy}><Send size={18}/></button></form></section><aside className="sources"><h2>Sources</h2>{sources.length === 0 && <p>No sources yet.</p>}{sources.map((src, i) => <article key={src.id}><a className="source-title" href={sourceHref(src.metadata.source_url)} target="_blank" rel="noreferrer">[{i + 1}] {src.metadata.source}</a><span>Page {src.metadata.page} · score {src.score.toFixed(3)}</span><p>{src.text.slice(0, 220)}...</p></article>)}</aside></section></main>;
}

createRoot(document.getElementById('root')).render(<App />);
