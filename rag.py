"""Retrieval-augmented policy assistant: chunking, Chroma vector store, retrieval and grounded answers.

Used by part_d4_rag_eval.py and copilot.py.
Embedding function: SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2") by default.
Set EMBEDDING=onnx to use Chroma's built-in ONNXMiniLM_L6_V2 (same model, no PyTorch).
"""
import glob
import os

import chromadb
from chromadb.utils import embedding_functions

from features import POLICIES
from llm_client import call_llm

FALLBACK = "I don't have enough information to answer that."
THRESHOLD = 0.32  # midpoint between the lowest answerable and highest unanswerable top-1 similarity

GROUNDED_SYSTEM = ("POLICY ASSISTANT. You answer subscriber questions about company policy. "
                   "Answer using only the context below. If the context does not contain the answer, "
                   "say that you do not have enough information to answer.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."

_client = None
_default = {}


def embedding_name():
    """Which embedding function is in use (for the README)."""
    return "ONNXMiniLM_L6_V2" if os.environ.get("EMBEDDING", "").lower() == "onnx" \
        else "SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)"


def make_embedding_function():
    """Return the embedding function chosen by the EMBEDDING environment variable."""
    if os.environ.get("EMBEDDING", "").lower() == "onnx":
        return embedding_functions.ONNXMiniLM_L6_V2()
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


def chunk_text(text, size=400, overlap=60):
    """Fixed-size character chunks starting every size - overlap characters.

    A start position is used only while start + overlap < len(text), so no chunk is made only of
    text the previous chunk already covered.
    """
    chunks, start, step = [], 0, size - overlap
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def load_policies():
    """Return {file name: text} for the five policy files."""
    return {os.path.basename(p): open(p, encoding="utf-8").read()
            for p in sorted(glob.glob(os.path.join(POLICIES, "*.txt")))}


def build_collection(size=400, overlap=60, name=None):
    """Chunk every policy file and store the chunks in an in-memory Chroma collection (cosine)."""
    global _client
    if _client is None:
        _client = chromadb.Client()
    name = name or f"policies_{size}_{overlap}"
    try:
        _client.delete_collection(name)
    except Exception:
        pass
    ef = make_embedding_function()
    try:
        col = _client.create_collection(name, embedding_function=ef, configuration={"hnsw": {"space": "cosine"}})
    except TypeError:  # older chromadb without the configuration argument
        col = _client.create_collection(name, embedding_function=ef, metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for fname, text in load_policies().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{fname}::{i}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def default_collection():
    """The 400/60 collection, built once per process."""
    if "col" not in _default:
        _default["col"] = build_collection(400, 60)
    return _default["col"]


def retrieve(query, k=3, collection=None):
    """Top-k chunks for a query: list of {source, chunk, similarity, text}; similarity = 1 - cosine distance."""
    col = collection or default_collection()
    res = col.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
    return [{"source": m["source"], "chunk": m["chunk"], "similarity": round(1 - d, 4), "text": doc}
            for doc, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


def format_context(hits):
    """Each chunk preceded by [<file name>] on its own line, chunks separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(question, threshold=THRESHOLD, collection=None, k=3):
    """Grounded answer. Below the similarity threshold, return the fallback without calling the model."""
    hits = retrieve(question, k, collection)
    if not hits or hits[0]["similarity"] < threshold:
        return {"answer": FALLBACK, "sources": [], "hits": hits, "called_model": False}
    user = f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"
    text = call_llm([{"role": "system", "content": GROUNDED_SYSTEM}, {"role": "user", "content": user}])
    return {"answer": text, "sources": sorted({h["source"] for h in hits}), "hits": hits, "called_model": True}


def answer_ungrounded(question):
    """The same question with no grounding instruction, no context and no threshold."""
    return call_llm([{"role": "system", "content": UNGROUNDED_SYSTEM}, {"role": "user", "content": question}])
