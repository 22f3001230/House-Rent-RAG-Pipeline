import os
import re
import uuid
import time
from typing import List, Dict, Any, Optional

import pandas as pd
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from google import genai


# ============================================================
# EMBEDDINGS (LOCAL)  -> quota-proof + fast
# ============================================================
_EMBEDDER = None

def get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")  # 384 dim
    return _EMBEDDER

def local_embed(texts: List[str]) -> List[List[float]]:
    embedder = get_embedder()
    return embedder.encode(texts, normalize_embeddings=True).tolist()


# ============================================================
# GEMINI
# ============================================================
def get_gemini_client(api_key: Optional[str] = None):
    api_key = api_key or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable")
    return genai.Client(api_key=api_key)


def gemini_generate(client, model: str, prompt: str, max_retries: int = 4) -> str:
    """
    Gemini generation with retry + quota fallback text.
    """
    for attempt in range(max_retries):
        try:
            res = client.models.generate_content(model=model, contents=prompt)
            return res.text
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                time.sleep(5 * (attempt + 1))
                continue
            return f"⚠️ Gemini error: {e}"
    return "⚠️ Gemini quota exceeded. Please enable billing / use another API key."


# ============================================================
# TEXT / CHUNKING
# ============================================================
def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    text = clean_text(text)
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


# ============================================================
# EXCEL -> DOCS
# ============================================================
def load_excel_as_text(filepath: str, sheet_name=0) -> List[str]:
    """
    Convert each row to a doc string. Supports sheet_name=None (all sheets)
    """
    data = pd.read_excel(filepath, sheet_name=sheet_name)
    docs = []

    def df_to_docs(df: pd.DataFrame, sheet: str):
        df = df.fillna("")
        for idx, row in df.iterrows():
            row_text = " | ".join([f"{col}: {row[col]}" for col in df.columns])
            docs.append(f"[SHEET={sheet} | ROW={idx}] {row_text}")

    if isinstance(data, dict):
        for sh, df in data.items():
            df_to_docs(df, str(sh))
    else:
        df_to_docs(data, str(sheet_name))

    return docs


# ============================================================
# CHROMADB
# ============================================================
def get_vector_store(persist_dir: str = "chroma_store", collection_name: str = "excel_rag_dim384"):
    chroma_client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )

    return chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection(persist_dir: str = "chroma_store", collection_name: str = "excel_rag_dim384"):
    chroma_client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    try:
        chroma_client.delete_collection(collection_name)
    except Exception:
        pass

    return chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


# ============================================================
# INDEX / RETRIEVE
# ============================================================
def index_documents(collection, documents: List[str]) -> Dict[str, int]:
    all_chunks, metadatas, ids = [], [], []

    for i, doc in enumerate(documents):
        for j, ch in enumerate(chunk_text(doc)):
            all_chunks.append(ch)
            metadatas.append({"doc_index": i, "chunk_index": j})
            ids.append(str(uuid.uuid4()))

    embeddings = local_embed(all_chunks)

    collection.add(
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
    )

    return {"docs": len(documents), "chunks": len(all_chunks)}


def retrieve(collection, query: str, k: int = 5) -> List[Dict[str, Any]]:
    q_emb = local_embed([query])[0]

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for d, m, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        hits.append({"text": d, "meta": m, "distance": dist})
    return hits
