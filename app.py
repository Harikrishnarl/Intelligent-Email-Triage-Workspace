# app.py
from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import numpy as np
import joblib
import re
import os
import sqlite3
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# RAG Engine Imports
import ollama
import faiss

app = Flask(__name__)

# --- CONFIGURATION ---
DB_FILE = "email_triage.db"
KNOWLEDGE_BASE_FILE = "knowledge_base.txt"
FAISS_INDEX_FILE = "local_vector_store.index"
KB_DOCS_CACHE_FILE = "kb_documents_cache.joblib"

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"
EMBEDDING_DIM = 768      
RAG_TOP_K = 3            
DISTANCE_THRESHOLD = 1.2 

# --- SYSTEM INITIALIZATION ---
def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS email_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            raw_text TEXT NOT NULL,
            cleaned_text TEXT,
            predicted_priority TEXT NOT NULL,
            confidence_score REAL NOT NULL,
            compound_sentiment REAL NOT NULL,
            negative_sentiment REAL NOT NULL,
            word_count INTEGER NOT NULL,
            exclamation_count INTEGER NOT NULL,
            ai_recommendation TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# --- CHUNKING & LOCAL VECTOR DB SETUP ---
kb_documents = []
faiss_index = None

def get_text_chunks(text, chunk_size=400, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += (chunk_size - overlap)
    return chunks

def init_rag_vector_store():
    global faiss_index, kb_documents
    if os.path.exists(FAISS_INDEX_FILE) and os.path.exists(KB_DOCS_CACHE_FILE):
        faiss_index = faiss.read_index(FAISS_INDEX_FILE)
        kb_documents = joblib.load(KB_DOCS_CACHE_FILE)
        return

    if not os.path.exists(KNOWLEDGE_BASE_FILE):
        return

    with open(KNOWLEDGE_BASE_FILE, "r", encoding="utf-8") as f:
        raw_content = f.read()

    raw_lines = [line.strip() for line in raw_content.split('\n') if line.strip()]
    kb_documents = []
    for line in raw_lines:
        if len(line) > 300:
            kb_documents.extend(get_text_chunks(line))
        else:
            kb_documents.append(line)

    if not kb_documents:
        return

    embeddings = []
    for doc in kb_documents:
        response = ollama.embeddings(model=EMBED_MODEL, prompt=doc)
        embeddings.append(response["embedding"])
    
    embeddings_matrix = np.array(embeddings).astype('float32')
    faiss_index = faiss.IndexFlatL2(EMBEDDING_DIM)
    faiss_index.add(embeddings_matrix)
    
    faiss.write_index(faiss_index, FAISS_INDEX_FILE)
    joblib.dump(kb_documents, KB_DOCS_CACHE_FILE)

try:
    init_rag_vector_store()
except Exception as e:
    print(f"RAG Initialization Error: {e}")

try:
    model = joblib.load("ensemble_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    expected_features = joblib.load("feature_columns.pkl")
    inverse_mapping = joblib.load("label_mapping.pkl")
except FileNotFoundError:
    print("Fatal Error: Please verify ML model .pkl targets exist.")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
sia = SentimentIntensityAnalyzer()

def clean_single_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    return " ".join([lemmatizer.lemmatize(w) for w in words if w not in stop_words])

# --- SHARED WORKSPACE CORE INTERACTION STYLES ---
CORE_CSS = """
:root {
    --bg-main: #060913;
    --bg-card: #0b1325;
    --bg-input: #050811;
    --border: #1e293b;
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
    --primary: #2563eb;
    --primary-hover: #1d4ed8;
    --high: #ef4444;
    --medium: #f59e0b;
    --low: #10b981;
}
* { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', sans-serif; }
body { background-color: var(--bg-main); color: var(--text-primary); min-height: 100vh; display: flex; flex-direction: column; }
header { background: var(--bg-card); padding: 18px 40px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }
header h1 { font-size: 18px; font-weight: 700; background: linear-gradient(to right, #fff, #94a3b8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; cursor: pointer; }
.sys-badge { font-size: 11px; background: rgba(37, 99, 235, 0.1); color: #3b82f6; padding: 4px 10px; border-radius: 6px; border: 1px solid rgba(37, 99, 235, 0.2); font-weight: 600; }
.nav-link-back { text-decoration: none; color: var(--text-secondary); font-size: 13px; font-weight: 500; display: flex; align-items: center; gap: 6px; transition: color 0.2s; }
.nav-link-back:hover { color: #fff; }
"""

# --- 1. NEW INTERACTIVE CENTRAL LANDING PAGE ---
@app.route("/", methods=["GET"])
def landing_page():
    html_page = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Intelligent Email Triage Workspace</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
        <style>
            __CORE_CSS_PLACEHOLDER__
            .hero-section { text-align: center; max-width: 700px; margin: 80px auto 40px auto; padding: 0 20px; }
            .hero-section h2 { font-size: 38px; font-weight: 700; letter-spacing: -1px; margin-bottom: 16px; background: linear-gradient(to bottom right, #fff, #64748b); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
            .hero-section p { color: var(--text-secondary); font-size: 15px; line-height: 1.6; }
            
            .grid-portal { display: grid; grid-template-columns: repeat(2, 1fr); gap: 30px; max-width: 900px; width: 100%; margin: 0 auto; padding: 0 40px 60px 40px; flex: 1; }
            @media (max-width: 680px) { .grid-portal { grid-template-columns: 1fr; } }
            
            .portal-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 16px; padding: 36px; display: flex; flex-direction: column; text-decoration: none; color: inherit; transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1); box-shadow: 0 4px 30px rgba(0,0,0,0.2); position: relative; overflow: hidden; }
            .portal-card::before { content: ''; position: absolute; top: 0; left: 0; width: 100%; height: 100%; background: linear-gradient(135deg, rgba(37,99,235,0.05) 0%, transparent 50%); opacity: 0; transition: opacity 0.25s; }
            .portal-card:hover { transform: translateY(-4px); border-color: #3b82f6; box-shadow: 0 12px 40px rgba(0,0,0,0.4); }
            .portal-card:hover::before { opacity: 1; }
            
            .icon-wrapper { width: 48px; height: 48px; background: rgba(255,255,255,0.03); border: 1px solid var(--border); border-radius: 10px; display: flex; align-items: center; justify-content: center; margin-bottom: 24px; color: #3b82f6; transition: all 0.25s; }
            .portal-card:hover .icon-wrapper { background: rgba(37,99,235,0.1); border-color: rgba(37,99,235,0.3); color: #60a5fa; }
            
            .card-title { font-size: 18px; font-weight: 600; margin-bottom: 8px; color: var(--text-primary); }
            .card-desc { font-size: 13.5px; color: var(--text-secondary); line-height: 1.5; margin-bottom: 24px; flex: 1; }
            .action-arrow { font-size: 13px; font-weight: 600; color: #3b82f6; display: flex; align-items: center; gap: 4px; }
            .portal-card:hover .action-arrow { color: #60a5fa; }
        </style>
    </head>
    <body>
        <header>
            <h1 onclick="window.location.href='/'">Intelligent Email Triage Workspace</h1>
            <div class="sys-badge">v2.1.0 OFFLINE NODE</div>
        </header>

        <section class="hero-section">
            <h2>Enterprise Language Intelligence Matrix</h2>
            <p></p>
        </section>

        <div class="grid-portal">
            <a href="/workspace" class="portal-card">
                <div class="icon-wrapper">
                    <svg width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M13 10V3L4 14h7v7l9-11h-7z"/></svg>
                </div>
                <div class="card-title">Real-Time Ingestion Console</div>
                <div class="card-desc">Stream incoming customer communication queries to calculate high-speed priority vectors, VADER sentiment balances, and generate local RAG contextual drafts.</div>
                <div class="action-arrow">Launch Terminal &rarr;</div>
            </a>

            <a href="/audit_logs" class="portal-card">
                <div class="icon-wrapper">
                    <svg width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
                </div>
                <div class="card-title">Persistent Audit Ledger</div>
                <div class="card-desc">Review indexed system tracking operations. Access complete SQLite data pipelines, past confidence indexes, raw tracking records, and machine generated recommendations.</div>
                <div class="action-arrow">Open Ledger History &rarr;</div>
            </a>
        </div>
    </body>
    </html>
    """.replace("__CORE_CSS_PLACEHOLDER__", CORE_CSS)
    return render_template_string(html_page)

# --- 2. UPGRADED MAIN INTERACTIVE WORKSPACE ---
@app.route("/workspace", methods=["GET"])
def workspace_page():
    html_page = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Ingestion Console - Workspace</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
        <style>
            __CORE_CSS_PLACEHOLDER__
            .app-container { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; padding: 30px 40px; max-width: 1600px; margin: 0 auto; width: 100%; flex: 1; }
            @media (max-width: 1024px) { .app-container { grid-template-columns: 1fr; padding: 20px; } }
            .panel { background: var(--bg-card); border: 1px solid var(--border); border-radius: 16px; padding: 30px; display: flex; flex-direction: column; box-shadow: 0 4px 20px rgba(0,0,0,0.4); }
            .panel-title { font-size: 18px; font-weight: 600; margin-bottom: 6px; }
            .panel-desc { color: var(--text-secondary); font-size: 13px; margin-bottom: 24px; line-height: 1.5; }
            label { font-size: 11px; font-weight: 600; text-transform: uppercase; color: var(--text-secondary); letter-spacing: 0.5px; margin-bottom: 8px; display: block; }
            textarea { width: 100%; height: 100%; min-height: 380px; background: var(--bg-input); border: 1px solid var(--border); border-radius: 12px; color: var(--text-primary); padding: 18px; font-size: 14px; line-height: 1.6; resize: none; outline: none; transition: all 0.2s; }
            textarea:focus { border-color: #3b82f6; box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.15); }
            .btn-action { background: #2563eb; color: white; border: none; padding: 16px; margin-top: 20px; border-radius: 12px; cursor: pointer; font-size: 15px; font-weight: 600; display: flex; align-items: center; justify-content: center; gap: 10px; transition: all 0.2s; }
            .btn-action:hover { background: #1d4ed8; transform: translateY(-1px); }
            .btn-action:disabled { opacity: 0.6; cursor: not-allowed; transform: none; }
            .placeholder-screen { display: flex; flex-direction: column; align-items: center; justify-content: center; flex: 1; min-height: 380px; color: var(--text-secondary); border: 2px dashed var(--border); border-radius: 12px; padding: 40px; text-align: center; }
            .placeholder-screen svg { width: 40px; height: 40px; color: #26354a; margin-bottom: 16px; }
            .output-screen { display: none; }
            .header-metrics { display: flex; justify-content: space-between; align-items: center; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px; }
            .priority-tag { padding: 4px 12px; border-radius: 30px; font-size: 12px; font-weight: 700; text-transform: uppercase; }
            .priority-tag.high { background: rgba(239, 68, 68, 0.1); color: var(--high); border: 1px solid rgba(239, 68, 68, 0.2); }
            .priority-tag.medium { background: rgba(245, 158, 11, 0.1); color: var(--medium); border: 1px solid rgba(245, 158, 11, 0.2); }
            .priority-tag.low { background: rgba(16, 185, 129, 0.1); color: var(--low); border: 1px solid rgba(16, 185, 129, 0.2); }
            .confidence-num { font-size: 26px; font-weight: 700; }
            .metric-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-bottom: 20px; }
            .metric-card { background: var(--bg-input); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; }
            .metric-label { font-size: 11px; color: var(--text-secondary); margin-bottom: 4px; }
            .metric-value { font-size: 15px; font-weight: 600; }
            .rag-box { background: var(--bg-input); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }
            .rag-bar { background: rgba(30, 41, 59, 0.5); padding: 10px 18px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); }
            .rag-bar span { font-size: 11px; font-weight: 600; color: #38bdf8; }
            pre { padding: 16px; font-size: 13.5px; line-height: 1.6; color: #e2e8f0; white-space: pre-wrap; word-break: break-word; overflow-y: auto; max-height: 240px; }
            .copy-btn { background: transparent; border: 1px solid var(--border); color: var(--text-secondary); padding: 5px 10px; font-size: 11px; border-radius: 6px; cursor: pointer; }
            .copy-btn:hover { background: #1e293b; color: #fff; }
            .spinner { width: 18px; height: 18px; border: 2.5px solid rgba(255,255,255,0.2); border-top-color: #fff; border-radius: 50%; animation: spin 0.6s linear infinite; display: none; }
            @keyframes spin { to { transform: rotate(360deg); } }
        </style>
    </head>
    <body>
        <header>
            <h1 onclick="window.location.href='/'">Intelligent Email Triage Workspace</h1>
            <a href="/" class="nav-link-back">&larr; Return Launcher</a>
        </header>

        <div class="app-container">
            <div class="panel">
                <div class="panel-title">Ingestion Terminal</div>
                <div class="panel-desc">Submit text to analyze priority levels and draft corporate contextual replies using local vector mappings.</div>
                <textarea id="emailInput" placeholder="Paste data body here..."></textarea>
                <button class="btn-action" id="submitBtn" onclick="processEmail()">
                    <span id="btnTxt">Analyze & Generate</span>
                    <div class="spinner" id="btnLoader"></div>
                </button>
            </div>

            <div class="panel">
                <div class="panel-title">Inference Engine Matrix</div>
                <div class="panel-desc">Real-time telemetry outputs paired with active language validation loops.</div>
                
                <div id="placeholder" class="placeholder-screen">
                    <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M13 10V3L4 14h7v7l9-11h-7z"></path></svg>
                    <p>Awaiting active transmission parameters.</p>
                </div>

                <div id="outputContainer" class="output-screen">
                    <div class="header-metrics">
                        <div>
                            <label>Triage Priority Assignment</label>
                            <span id="pTag" class="priority-tag">LOW</span>
                        </div>
                        <div style="text-align: right;">
                            <label>Model Certainty</label>
                            <div class="confidence-num" id="confVal">0.00%</div>
                        </div>
                    </div>

                    <div class="metric-grid">
                        <div class="metric-card"><div class="metric-label">VADER Compound Score</div><div class="metric-value" id="compVal">0.0000</div></div>
                        <div class="metric-card"><div class="metric-label">Negative Magnitude</div><div class="metric-value" id="negVal">0.0000</div></div>
                        <div class="metric-card"><div class="metric-label">Word Count</div><div class="metric-value" id="wordVal">0</div></div>
                        <div class="metric-card"><div class="metric-label">Exclamation Layouts</div><div class="metric-value" id="excVal">0</div></div>
                    </div>

                    <label>RAG Context-Aware Smart Reply</label>
                    <div class="rag-box">
                        <div class="rag-bar"><span>FAISS RECOVERY REPLY</span><button class="copy-btn" id="copyBtn" onclick="copyDraft()">Copy Reply</button></div>
                        <pre id="replyOutput"></pre>
                    </div>
                </div>
            </div>
        </div>

        <script>
            async function processEmail() {
                const text = document.getElementById('emailInput').value.trim();
                if(!text) return alert("Warning: Payload cannot be completely blank.");
                const btnTxt = document.getElementById('btnTxt');
                const btnLoader = document.getElementById('btnLoader');
                const submitBtn = document.getElementById('submitBtn');
                btnTxt.style.display = 'none'; btnLoader.style.display = 'block'; submitBtn.disabled = true;

                try {
                    const res = await fetch('/predict', {
                        method: 'POST', headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({ text: text })
                    });
                    const data = await res.json();
                    if(data.status === "success") {
                        document.getElementById('placeholder').style.display = 'none';
                        document.getElementById('outputContainer').style.display = 'block';
                        const p = data.analysis.predicted_priority;
                        const tag = document.getElementById('pTag');
                        tag.innerText = p; tag.className = 'priority-tag ' + p.toLowerCase();
                        document.getElementById('confVal').innerText = (data.analysis.confidence_score * 100).toFixed(2) + "%";
                        document.getElementById('compVal').innerText = data.analysis.sentiment.compound.toFixed(4);
                        document.getElementById('negVal').innerText = data.analysis.sentiment.neg.toFixed(4);
                        document.getElementById('wordVal').innerText = text.split(/\s+/).filter(Boolean).length;
                        document.getElementById('excVal').innerText = (text.match(/!/g) || []).length;
                        document.getElementById('replyOutput').innerText = data.ai_response_recommendation;
                    }
                } catch (e) { console.error(e); } finally { btnTxt.style.display = 'block'; btnLoader.style.display = 'none'; submitBtn.disabled = false; }
            }
            function copyDraft() {
                const text = document.getElementById('replyOutput').innerText; if(!text) return;
                navigator.clipboard.writeText(text); const btn = document.getElementById('copyBtn'); btn.innerText = "Copied!";
                setTimeout(() => { btn.innerText = "Copy Reply"; }, 2000);
            }
        </script>
    </body>
    </html>
    """.replace("__CORE_CSS_PLACEHOLDER__", CORE_CSS)
    return render_template_string(html_page)

# --- 3. DEDICATED FULL SCREEN AUDIT HISTORY LEDGER ---
@app.route("/audit_logs", methods=["GET"])
def audit_logs_page():
    html_page = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Audit Logs - History Ledger</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
        <style>
            __CORE_CSS_PLACEHOLDER__
            .ledger-container { max-width: 1400px; width: 100%; margin: 40px auto; padding: 0 40px; flex: 1; display: flex; flex-direction: column; }
            .title-bar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; }
            .table-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 16px; overflow: hidden; box-shadow: 0 4px 20px rgba(0,0,0,0.3); flex: 1; }
            
            table { width: 100%; border-collapse: collapse; text-align: left; font-size: 13.5px; }
            th { background: rgba(30, 41, 59, 0.4); padding: 16px 20px; font-weight: 600; text-transform: uppercase; font-size: 11px; color: var(--text-secondary); letter-spacing: 0.5px; border-bottom: 1px solid var(--border); }
            td { padding: 18px 20px; border-bottom: 1px solid #131b2c; color: #cbd5e1; vertical-align: middle; }
            tr:hover td { background: #10192e; }
            
            .badge-p { font-weight: 700; font-size: 11px; text-transform: uppercase; padding: 4px 10px; border-radius: 20px; display: inline-block; text-align: center; }
            .badge-p.high { background: rgba(239, 68, 68, 0.1); color: var(--high); border: 1px solid rgba(239, 68, 68, 0.2); }
            .badge-p.medium { background: rgba(245, 158, 11, 0.1); color: var(--medium); border: 1px solid rgba(245, 158, 11, 0.2); }
            .badge-p.low { background: rgba(16, 185, 129, 0.1); color: var(--low); border: 1px solid rgba(16, 185, 129, 0.2); }
            
            .text-truncated { max-width: 380px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--text-secondary); }
            .mono-txt { font-family: 'JetBrains Mono', monospace; font-size: 12.5px; }
            .empty-state { padding: 80px; text-align: center; color: var(--text-secondary); }
            .refresh-btn { background: transparent; border: 1px solid var(--border); color: var(--text-primary); padding: 8px 16px; font-size: 13px; font-weight: 500; border-radius: 8px; cursor: pointer; transition: all 0.2s; }
            .refresh-btn:hover { background: #1e293b; border-color: #475569; }
        </style>
    </head>
    <body>
        <header>
            <h1 onclick="window.location.href='/'">Intelligent Email Triage Workspace</h1>
            <a href="/" class="nav-link-back">&larr; Return Launcher</a>
        </header>

        <div class="ledger-container">
            <div class="title-bar">
                <div>
                    <h2 style="font-size: 22px; font-weight: 600;">System Transaction Records</h2>
                    <p style="color: var(--text-secondary); font-size: 13px; margin-top: 4px;">Auditing complete database telemetry history rows compiled in SQLite local architecture.</p>
                </div>
                <button class="refresh-btn" onclick="window.location.reload()">Refresh Dataset</button>
            </div>

            <div class="table-card" id="tableCard">
                </div>
        </div>

        <script>
            window.addEventListener('DOMContentLoaded', loadLedgerData);

            async function loadLedgerData() {
                try {
                    const res = await fetch('/get_history');
                    const data = await res.json();
                    const container = document.getElementById('tableCard');
                    
                    if (data.status === "success" && data.history.length > 0) {
                        let htmlTable = '<table><thead><tr><th>Log ID</th><th>Timestamp</th><th>Assigned Priority</th><th>Certainty</th><th>Sentiment Score</th><th>Raw Payload Sample</th></tr></thead><tbody>';
                        
                        data.history.forEach(row => {
                            const priorityClass = row.predicted_priority.toLowerCase();
                            const certainty = (row.confidence_score * 100).toFixed(2);
                            const scoreColor = row.compound_sentiment >= 0 ? 'var(--low)' : 'var(--high)';
                            const scoreVal = row.compound_sentiment.toFixed(4);
                            const safeText = escapeHtml(row.raw_text);
                            
                            htmlTable += '<tr>' +
                                '<td class="mono-txt" style="color: #475569;">#LOG-' + row.id + '</td>' +
                                '<td style="color: var(--text-secondary);">' + row.timestamp + '</td>' +
                                '<td><span class="badge-p ' + priorityClass + '">' + row.predicted_priority + '</span></td>' +
                                '<td class="mono-txt">' + certainty + '%</td>' +
                                '<td class="mono-txt" style="color: ' + scoreColor + '">' + scoreVal + '</td>' +
                                '<td><div class="text-truncated">' + safeText + '</div></td>' +
                            '</tr>';
                        });
                        
                        htmlTable += '</tbody></table>';
                        container.innerHTML = htmlTable;
                    } else {
                        container.innerHTML = '<div class="empty-state"><p>No operational entries logged into persistent SQLite registers yet.</p></div>';
                    }
                } catch(e) {
                    console.error("Ledger acquisition bottleneck caught:", e);
                }
            }

            function escapeHtml(text) {
                return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
            }
        </script>
    </body>
    </html>
    """.replace("__CORE_CSS_PLACEHOLDER__", CORE_CSS)
    return render_template_string(html_page)

# --- BACKEND API LOG DATA HOOK ---
@app.route("/get_history", methods=["GET"])
def get_history():
    try:
        conn = sqlite3.connect(DB_FILE)
        df = pd.read_sql_query("SELECT id, timestamp, predicted_priority, confidence_score, compound_sentiment, raw_text FROM email_logs ORDER BY id DESC LIMIT 40", conn)
        conn.close()
        return jsonify({"status": "success", "history": df.to_dict(orient="records")})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# --- PREDICTIVE INFERENCE ENGINE WITH ADVANCED RAG ---
@app.route("/predict", methods=["POST"])
def predict():
    global faiss_index, kb_documents
    data = request.get_json(force=True)
    email_text = data["text"]
    sentiment_scores = sia.polarity_scores(email_text)
    
    cleaned = clean_single_text(email_text)
    tfidf_vector = tfidf.transform([cleaned]).toarray()
    tfidf_df = pd.DataFrame(tfidf_vector, columns=[f"tfidf_{i}" for i in range(tfidf_vector.shape[1])])
    
    word_count = len(email_text.split())
    exclamation_count = email_text.count('!')
    
    meta_data = {
        'compound': sentiment_scores['compound'], 'pos': sentiment_scores['pos'], 'neg': sentiment_scores['neg'],
        'char_count': len(email_text), 'word_count': word_count, 'exclamation_count': exclamation_count
    }
    meta_df = pd.DataFrame([meta_data])
    input_features = pd.concat([tfidf_df, meta_df], axis=1)
    input_features.columns = input_features.columns.astype(str)
    input_features = input_features.reindex(columns=expected_features, fill_value=0)
    
    prediction_id = model.predict(input_features)[0]
    probabilities = model.predict_proba(input_features)[0]
    
    predicted_priority = inverse_mapping[prediction_id]
    confidence_score = float(probabilities[prediction_id])
    
    retrieved_context_chunks = []
    if faiss_index is not None and len(kb_documents) > 0:
        try:
            query_vector = ollama.embeddings(model=EMBED_MODEL, prompt=email_text)["embedding"]
            query_matrix = np.array([query_vector]).astype('float32')
            distances, indices = faiss_index.search(query_matrix, k=RAG_TOP_K)
            
            for dist, idx in zip(distances[0], indices[0]):
                if idx != -1 and dist <= DISTANCE_THRESHOLD:
                    retrieved_context_chunks.append(kb_documents[idx])
        except Exception as rag_err:
            print(f"RAG Retrieval error: {rag_err}")

    if retrieved_context_chunks:
        context_str = "\n".join([f"- {c}" for c in retrieved_context_chunks])
    else:
        context_str = "No matching reference corporate database guidelines match this query criteria safely."

    system_prompt = (
        f"You are an expert Enterprise Support Tier-2 Agent. Draft a clean, corporate email response layout "
        f"based strictly on the following company guidelines.\n\n"
        f"CRITICAL OPERATIONAL RULES:\n"
        f"1. Use ONLY the facts provided in the Context Guideline block below. Do not invent details.\n"
        f"2. If the Context Guideline states that no records match, state that the request has been escalated "
        f"to custom human operations teams.\n"
        f"3. Keep the template structure brief, actionable, and formatted cleanly using brackets for placeholders.\n\n"
        f"Context Guideline:\n{context_str}"
    )
    
    try:
        llm_response = ollama.generate(
            model=LLM_MODEL,
            system=system_prompt,
            prompt=f"Incoming Customer Email Transmission: {email_text}"
        )
        generated_reply = llm_response["response"].strip()
    except Exception as llm_err:
        generated_reply = f"Error generating automated response via Ollama: {llm_err}"
    
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        insert_query = """
            INSERT INTO email_logs (
                raw_text, cleaned_text, predicted_priority, confidence_score, 
                compound_sentiment, negative_sentiment, word_count, exclamation_count, ai_recommendation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        record_values = (
            email_text, cleaned, predicted_priority, round(confidence_score, 4),
            round(sentiment_scores['compound'], 4), round(sentiment_scores['neg'], 4),
            word_count, exclamation_count, generated_reply
        )
        cursor.execute(insert_query, record_values)
        conn.commit()
        cursor.close(); conn.close()
    except Exception as db_err:
        print(f"Database Logging Failure: {db_err}")

    return jsonify({
        "status": "success",
        "analysis": {
            "predicted_priority": predicted_priority,
            "confidence_score": round(confidence_score, 4),
            "sentiment": sentiment_scores
        },
        "ai_response_recommendation": generated_reply
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)