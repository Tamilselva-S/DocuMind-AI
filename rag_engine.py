"""Core retrieval-augmented generation pipeline for DocuMind AI."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
import numpy as np
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_model = None


def embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    return _model


def load_pdf_bytes(pdf_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """Extract page-level text so every chunk can cite its original page."""
    import io
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            pages.append({"text": text, "source": filename, "page": page_number})
    return pages


def split_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into overlapping chunks, preferring sentence boundaries."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = max(text.rfind(". ", start, end), text.rfind("? ", start, end), text.rfind("! ", start, end))
            if boundary > start + int(chunk_size * 0.55):
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_index(pages: list[dict[str, Any]], index_dir: Path, chunk_size: int = 800, overlap: int = 120) -> int:
    """Create embeddings for all chunks and persist vectors + metadata locally."""
    index_dir.mkdir(parents=True, exist_ok=True)
    metadata = []
    for page in pages:
        for chunk in split_text(page["text"], chunk_size, overlap):
            metadata.append({
                "text": chunk,
                "source": page["source"],
                "page": int(page["page"])
            })
    if not metadata:
        raise ValueError("No text chunks were created.")
    texts = [item["text"] for item in metadata]
    vectors = embedding_model().encode(
        texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")
    np.save(index_dir / "vectors.npy", vectors)
    (index_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(metadata)


def load_index(index_dir: Path) -> dict[str, Any]:
    vector_path, metadata_path = index_dir / "vectors.npy", index_dir / "metadata.json"
    if not vector_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("No index found. Upload and process PDF documents first.")
    return {
        "vectors": np.load(vector_path),
        "metadata": json.loads(metadata_path.read_text(encoding="utf-8"))
    }


def retrieve(question: str, index: dict[str, Any], top_k: int = 4) -> list[dict[str, Any]]:
    """Cosine similarity retrieval. Vectors are normalized, so dot product = cosine."""
    query_vector = embedding_model().encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")[0]
    scores = index["vectors"] @ query_vector
    best_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in best_indices:
        item = dict(index["metadata"][int(idx)])
        item["score"] = float(scores[int(idx)])
        results.append(item)
    return results


def generate_with_ollama(question: str, contexts: list[dict[str, Any]], model_name: str) -> str:
    context_text = "\n\n".join(
        f"[Source: {c['source']}, page {c['page']}]\n{c['text']}" for c in contexts
    )
    prompt = f"""You are DocuMind, a careful document question-answering assistant.
Answer the question using ONLY the context below.
If the answer is not present, clearly say: "I couldn't find this information in the uploaded documents."
Do not invent facts. Cite supporting sources using [filename, page number].
Be concise and explain uncertainty when needed.

CONTEXT:
{context_text}

QUESTION: {question}

ANSWER:"""
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model_name, "prompt": prompt, "stream": False},
        timeout=180
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def extractive_fallback(question: str, contexts: list[dict[str, Any]]) -> str:
    """Useful fallback if Ollama is not installed/running: show retrieved evidence."""
    if not contexts:
        return "I couldn't find relevant information in the uploaded documents."
    best = contexts[0]
    return (
        "The local LLM is unavailable, so here is the most relevant retrieved passage "
        "instead of a generated answer:\n\n"
        f"> {best['text']}\n\n"
        f"**Source:** {best['source']}, page {best['page']}\n\n"
        "Start Ollama and pull a model to enable natural-language answers."
    )


def answer_question(question: str, index: dict[str, Any], model_name: str = "llama3.2:3b", top_k: int = 4) -> dict[str, Any]:
    contexts = retrieve(question, index, top_k=top_k)
    try:
        answer = generate_with_ollama(question, contexts, model_name)
        if not answer:
            answer = extractive_fallback(question, contexts)
    except (requests.RequestException, ValueError, KeyError):
        answer = extractive_fallback(question, contexts)
    sources = [
        {"source": c["source"], "page": c["page"], "score": c["score"], "text": c["text"]}
        for c in contexts
    ]
    return {"answer": answer, "sources": sources}


def list_indexed_documents(index_dir: Path) -> list[str]:
    path = index_dir / "metadata.json"
    if not path.exists():
        return []
    metadata = json.loads(path.read_text(encoding="utf-8"))
    return sorted({item["source"] for item in metadata})


def delete_index(index_dir: Path) -> None:
    for filename in ("vectors.npy", "metadata.json"):
        path = index_dir / filename
        if path.exists():
            path.unlink()
