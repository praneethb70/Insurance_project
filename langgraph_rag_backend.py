from __future__ import annotations

import os
import sqlite3
import tempfile
import json
import time
import threading
from functools import lru_cache
from typing import Annotated, Any, Dict, Optional, TypedDict

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

# -------------------
# 1. LLM + embeddings
# -------------------
@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "qwen/qwen3-32b"),
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=None,
        max_retries=2,
        api_key=os.getenv("GROQ_API_KEY"),
    )


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        encode_kwargs={"normalize_embeddings": True},
    )


# -------------------
# 1b. Semantic cache (SQLite, cosine similarity)
# -------------------
SEMANTIC_CACHE_TABLE = "semantic_cache"
SEMANTIC_CACHE_TTL_SECONDS = 3 * 24 * 60 * 60  # 3 days
SEMANTIC_CACHE_THRESHOLD = 0.95


def _normalize_query(q: str) -> str:
    # basic normalization: lowercase + collapse whitespace
    return " ".join((q or "").strip().lower().split())


def _extract_important_tokens(text: str) -> list[str]:
    """
    Lightweight tokenization for cache-compat checks.
    We intentionally keep it simple (no extra deps).
    """
    t = _normalize_query(text)
    if not t:
        return []
    # keep only alnum and spaces
    cleaned = []
    for ch in t:
        cleaned.append(ch if (ch.isalnum() or ch.isspace()) else " ")
    words = [w for w in "".join(cleaned).split() if w]
    stop = {
        "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "and", "or",
        "in", "on", "for", "with", "about", "explain", "tell", "me", "what", "which",
        "policy", "plan", "lic",
    }
    # prioritize longer/rarer-looking tokens (e.g., "utsav", "umang")
    important = [w for w in words if w not in stop and len(w) >= 4]
    # de-dup preserving order
    seen = set()
    out = []
    for w in important:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _answer_compatible_with_query(query: str, answer: str) -> bool:
    """
    Guardrail: only use cache when the cached answer actually matches the query topic.
    Prevents incorrect reuse like "utsav" question returning "umang" answer.
    """
    q_tokens = _extract_important_tokens(query)
    if not q_tokens:
        return True
    a = _normalize_query(answer)
    # Require at least the longest important token to appear in the answer.
    longest = max(q_tokens, key=len)
    return longest in a


def _should_cache_answer(answer: str) -> bool:
    """
    Avoid caching "not found / cannot answer" responses which are prone to being wrong
    or becoming wrong after corpus changes.
    """
    a = _normalize_query(answer)
    if not a:
        return False
    deny_phrases = [
        "does not contain",
        "do not have information",
        "i cannot provide",
        "i can't provide",
        "not available in the document",
        "upload a pdf first",
        "no document indexed",
    ]
    return not any(p in a for p in deny_phrases)


def _kb_signature() -> str:
    """
    Cache safety: prevent returning cached answers after the PDF corpus changes.
    """
    parts = []
    for fn in sorted(_SHARED_METADATA.keys()):
        m = _SHARED_METADATA.get(fn) or {}
        parts.append(f"{fn}:{m.get('chunks', 0)}")
    return "|".join(parts)


_CACHE_CONN_LOCAL = threading.local()


def get_cache_conn() -> sqlite3.Connection:
    """
    SQLite connections are not thread-safe by default.
    Streamlit + LangGraph may call this from different threads, so we keep a per-thread connection.
    """
    conn = getattr(_CACHE_CONN_LOCAL, "conn", None)
    if conn is not None:
        return conn

    conn = sqlite3.connect(
        database=os.getenv("SEMANTIC_CACHE_DB", os.getenv("CHECKPOINT_DB", "chatbot.db")),
        check_same_thread=False,
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {SEMANTIC_CACHE_TABLE} (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          normalized_query TEXT NOT NULL,
          raw_query TEXT,
          embedding_json TEXT NOT NULL,
          answer TEXT NOT NULL,
          metadata_json TEXT,
          kb_signature TEXT,
          created_at INTEGER NOT NULL,
          expires_at INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{SEMANTIC_CACHE_TABLE}_expires ON {SEMANTIC_CACHE_TABLE}(expires_at)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{SEMANTIC_CACHE_TABLE}_kb ON {SEMANTIC_CACHE_TABLE}(kb_signature)"
    )
    conn.commit()

    _CACHE_CONN_LOCAL.conn = conn
    return conn


def _dot(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def semantic_cache_get(
    query: str,
    *,
    threshold: float = SEMANTIC_CACHE_THRESHOLD,
) -> Optional[dict]:
    """
    Return cached answer if cosine similarity >= threshold and entry not expired.
    Uses dot product as cosine similarity because embeddings are normalized.
    """
    normalized = _normalize_query(query)
    if not normalized:
        return None

    now = int(time.time())
    kb_sig = _kb_signature()

    # embed query (already normalized vectors via BGE normalize_embeddings=True)
    q_emb = get_embeddings().embed_query(normalized)

    conn = get_cache_conn()
    # purge expired opportunistically
    conn.execute(f"DELETE FROM {SEMANTIC_CACHE_TABLE} WHERE expires_at <= ?", (now,))

    rows = conn.execute(
        f"""
        SELECT normalized_query, raw_query, embedding_json, answer, metadata_json, created_at, expires_at
        FROM {SEMANTIC_CACHE_TABLE}
        WHERE expires_at > ? AND (kb_signature = ? OR kb_signature IS NULL)
        """,
        (now, kb_sig),
    ).fetchall()

    best = None
    best_score = threshold
    for n_q, raw_q, emb_json, ans, meta_json, created_at, expires_at in rows:
        try:
            emb = json.loads(emb_json)
        except Exception:
            continue
        if not isinstance(emb, list):
            continue
        score = _dot(q_emb, emb)
        if score >= best_score:
            # Extra guardrail: ensure cached answer matches current query topic.
            if _answer_compatible_with_query(query, ans):
                best_score = score
                best = {
                    "normalized_query": n_q,
                    "raw_query": raw_q,
                    "answer": ans,
                    "metadata": json.loads(meta_json) if meta_json else None,
                    "score": score,
                    "created_at": created_at,
                    "expires_at": expires_at,
                }

    conn.commit()
    return best


def semantic_cache_set(
    query: str,
    *,
    answer: str,
    metadata: Optional[dict] = None,
    ttl_seconds: int = SEMANTIC_CACHE_TTL_SECONDS,
) -> None:
    normalized = _normalize_query(query)
    if not normalized or not answer:
        return

    now = int(time.time())
    expires_at = now + int(ttl_seconds)
    kb_sig = _kb_signature()
    emb = get_embeddings().embed_query(normalized)

    conn = get_cache_conn()
    conn.execute(
        f"""
        INSERT INTO {SEMANTIC_CACHE_TABLE}
        (normalized_query, raw_query, embedding_json, answer, metadata_json, kb_signature, created_at, expires_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            normalized,
            query,
            json.dumps(emb),
            answer,
            json.dumps(metadata, default=str) if metadata is not None else None,
            kb_sig,
            now,
            expires_at,
        ),
    )
    conn.commit()

# -------------------
# 2. PDF retriever store (shared)
# -------------------
_SHARED_RETRIEVER: Any = None
_SHARED_VECTOR_STORE: Any = None
_SHARED_CHUNKS: Dict[str, list] = {}  # {filename: list_of_chunks}
_SHARED_METADATA: Dict[str, dict] = {} # {filename: metadata_summary}


def _get_retriever(_: Optional[str] = None):
    """Fetch the shared retriever (thread_id is ignored in shared-only mode)."""
    return _SHARED_RETRIEVER


def _pdf_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
    )


def _rebuild_shared_index(search_k: int = 5) -> None:
    """Rebuild the shared FAISS vector store + retriever from all currently ingested chunks."""
    global _SHARED_RETRIEVER, _SHARED_VECTOR_STORE

    all_docs = []
    for file_chunks in _SHARED_CHUNKS.values():
        all_docs.extend(file_chunks)

    if not all_docs:
        _SHARED_VECTOR_STORE = None
        _SHARED_RETRIEVER = None
        return

    _SHARED_VECTOR_STORE = FAISS.from_documents(all_docs, get_embeddings())
    _SHARED_RETRIEVER = _SHARED_VECTOR_STORE.as_retriever(
        search_type="similarity", search_kwargs={"k": search_k}
    )


def chunk_and_index_pdfs(
    *,
    pdf_paths: Optional[list[str]] = None,
    pdf_bytes: Optional[list[tuple[str, bytes]]] = None,
    thread_id: Optional[str] = None,
    search_k: int = 5,
    persist_dir: Optional[str] = None,
) -> dict:
    """
    Chunk and index PDFs into the shared FAISS vector index.

    Supports both:
    - Backend ingestion via file paths: `pdf_paths=["/path/a.pdf", ...]`
    - On-screen ingestion via bytes: `pdf_bytes=[("a.pdf", b"..."), ...]`

    Returns a summary that can be shown in a UI.
    """
    if (not pdf_paths) and (not pdf_bytes):
        raise ValueError("Provide at least one of pdf_paths or pdf_bytes.")

    splitter = _pdf_splitter()
    newly_ingested_files: list[str] = []

    global _SHARED_CHUNKS, _SHARED_METADATA

    # Ingest path-based PDFs (backend ingestion)
    for path in (pdf_paths or []):
        if not path:
            continue
        if not os.path.isfile(path):
            raise FileNotFoundError(f"PDF not found: {path}")
        if not path.lower().endswith(".pdf"):
            continue

        filename = os.path.basename(path)
        loader = PyPDFLoader(path)
        docs = loader.load()
        chunks = splitter.split_documents(docs)
        for c in chunks:
            c.metadata = dict(c.metadata or {})
            c.metadata["source"] = filename
            c.metadata["filename"] = filename

        _SHARED_CHUNKS[filename] = chunks
        _SHARED_METADATA[filename] = {
            "filename": filename,
            "documents": len(docs),
            "chunks": len(chunks),
        }
        newly_ingested_files.append(filename)

    # Ingest byte-based PDFs (UI/on-screen ingestion)
    for name, blob in (pdf_bytes or []):
        if not blob:
            continue

        safe_name = name or "uploaded.pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(blob)
            temp_path = temp_file.name

        try:
            loader = PyPDFLoader(temp_path)
            docs = loader.load()
            chunks = splitter.split_documents(docs)
            for c in chunks:
                c.metadata = dict(c.metadata or {})
                c.metadata["source"] = safe_name
                c.metadata["filename"] = safe_name

            _SHARED_CHUNKS[safe_name] = chunks
            _SHARED_METADATA[safe_name] = {
                "filename": safe_name,
                "documents": len(docs),
                "chunks": len(chunks),
            }
            newly_ingested_files.append(safe_name)
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    _rebuild_shared_index(search_k=search_k)

    if persist_dir and _SHARED_VECTOR_STORE is not None:
        os.makedirs(persist_dir, exist_ok=True)
        _SHARED_VECTOR_STORE.save_local(persist_dir)
        with open(os.path.join(persist_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(_SHARED_METADATA, f, ensure_ascii=False, indent=2)

    # Shared-only mode: thread_id is intentionally ignored for retrieval/indexing.

    return {
        "ingested_files": newly_ingested_files,
        "files": list(_SHARED_METADATA.keys()),
        "total_documents": sum(m["documents"] for m in _SHARED_METADATA.values()),
        "total_chunks": sum(m["chunks"] for m in _SHARED_METADATA.values()),
    }


def load_vector_index(
    persist_dir: str,
    *,
    search_k: int = 5,
) -> dict:
    """
    Load a previously persisted FAISS vector index into the current process.

    This is what enables Streamlit (or any other process) to use PDFs ingested by a backend job.
    """
    if not persist_dir or not os.path.isdir(persist_dir):
        raise NotADirectoryError(f"Not a directory: {persist_dir}")

    global _SHARED_VECTOR_STORE, _SHARED_RETRIEVER, _SHARED_METADATA, _SHARED_CHUNKS

    _SHARED_VECTOR_STORE = FAISS.load_local(
        persist_dir, get_embeddings(), allow_dangerous_deserialization=True
    )
    _SHARED_RETRIEVER = _SHARED_VECTOR_STORE.as_retriever(
        search_type="similarity", search_kwargs={"k": search_k}
    )

    meta_path = os.path.join(persist_dir, "metadata.json")
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            _SHARED_METADATA = json.load(f) or {}
    else:
        _SHARED_METADATA = {}

    # Chunks aren't required for retrieval once FAISS is loaded; keep empty unless you need rebuild/delete.
    _SHARED_CHUNKS = {}

    return thread_document_metadata(thread_id="loaded")


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Backwards-compatible wrapper for UI uploads.

    Chunks + indexes the uploaded PDF into the shared vector index.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    summary = chunk_and_index_pdfs(
        pdf_bytes=[(filename or "uploaded.pdf", file_bytes)],
        thread_id=str(thread_id),
    )
    # Return per-file metadata (legacy behavior)
    return _SHARED_METADATA.get(filename or "uploaded.pdf", summary)


# -------------------
# 3. Tools
# -------------------
@lru_cache(maxsize=1)
def get_search_tool() -> DuckDuckGoSearchRun:
    return DuckDuckGoSearchRun(region=os.getenv("DDG_REGION", "us-en"))


@tool
def rag_tool(query: str, thread_id: Optional[str] = None) -> dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    Always include the thread_id when calling this tool.
    """
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query,
        }

    result = retriever.invoke(query)
    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "source_files": list(_SHARED_METADATA.keys()),
    }


@lru_cache(maxsize=1)
def get_tools():
    # NOTE: `rag_tool` is a Tool already (because of @tool decorator)
    return [get_search_tool(), rag_tool]


@lru_cache(maxsize=1)
def get_llm_with_tools():
    return get_llm().bind_tools(get_tools())

# -------------------
# 4. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 5. Nodes
# -------------------
def chat_node(state: ChatState, config=None):
    """LLM node that may answer or request a tool call."""
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    # Semantic cache: if user asks a semantically-similar question, return cached answer immediately.
    last_user_query = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            last_user_query = msg.content
            break
    if last_user_query:
        cached = semantic_cache_get(last_user_query, threshold=SEMANTIC_CACHE_THRESHOLD)
        if cached and cached.get("answer"):
            return {
                "messages": [
                    AIMessage(
                        content=cached["answer"],
                        additional_kwargs={
                            "semantic_cache_hit": True,
                            "semantic_cache_score": cached.get("score"),
                            "semantic_cache_matched_query": cached.get("raw_query") or cached.get("normalized_query"),
                            "semantic_cache_created_at": cached.get("created_at"),
                        },
                    )
                ]
            }

    system_message = SystemMessage(
        content=(
            "You are a helpful assistant. For questions about the uploaded PDF, call "
            "the `rag_tool` and include the thread_id "
            f"`{thread_id}`. You can also use the web search "
            "tool when helpful. If no document is available, ask the user "
            "to upload a PDF."
        )
    )

    messages = [system_message, *state["messages"]]
    response = get_llm_with_tools().invoke(messages, config=config)

    # Cache only final answers (skip tool-call messages).
    try:
        tool_calls = getattr(response, "tool_calls", None)
    except Exception:
        tool_calls = None
    if isinstance(response, AIMessage):
        response.additional_kwargs = dict(response.additional_kwargs or {})
        response.additional_kwargs.setdefault("semantic_cache_hit", False)
    if last_user_query and isinstance(response, AIMessage) and not tool_calls:
        if _should_cache_answer(response.content):
            semantic_cache_set(
                last_user_query,
                answer=response.content,
                metadata={
                    "thread_id": str(thread_id) if thread_id is not None else None,
                    "source_files": list(_SHARED_METADATA.keys()),
                },
            )
    return {"messages": [response]}


@lru_cache(maxsize=1)
def get_tool_node() -> ToolNode:
    return ToolNode(get_tools())

# -------------------
# 6. Checkpointer
# -------------------
@lru_cache(maxsize=1)
def get_checkpointer() -> SqliteSaver:
    conn = sqlite3.connect(database=os.getenv("CHECKPOINT_DB", "chatbot.db"), check_same_thread=False)
    return SqliteSaver(conn=conn)

# -------------------
# 7. Graph
# -------------------
def build_chatbot():
    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", get_tool_node())

    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    return graph.compile(checkpointer=get_checkpointer())


# Backwards-compatible module-level chatbot used by Streamlit
chatbot = build_chatbot()

# -------------------
# 8. Helpers
# -------------------
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in get_checkpointer().list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def thread_has_document(thread_id: str) -> bool:
    return _SHARED_RETRIEVER is not None


def thread_document_metadata(thread_id: str) -> dict:
    if _SHARED_RETRIEVER is not None:
        # Return a summary of all files
        total_docs = sum(m['documents'] for m in _SHARED_METADATA.values())
        total_chunks = sum(m['chunks'] for m in _SHARED_METADATA.values())
        return {
            "files": list(_SHARED_METADATA.keys()),
            "total_documents": total_docs,
            "total_chunks": total_chunks,
        }
    return {
        "files": [],
        "total_documents": 0,
        "total_chunks": 0,
    }


def delete_pdf(filename: str):
    """Remove a PDF from the shared index and rebuild the retriever."""
    global _SHARED_CHUNKS, _SHARED_METADATA
    
    if filename in _SHARED_CHUNKS:
        del _SHARED_CHUNKS[filename]
    if filename in _SHARED_METADATA:
        del _SHARED_METADATA[filename]

    _rebuild_shared_index(search_k=5)


def get_shared_metadata() -> dict:
    return _SHARED_METADATA


def ingest_pdfs_from_directory(
    directory: str,
    *,
    recursive: bool = True,
    thread_id: Optional[str] = None,
    search_k: int = 5,
    persist_dir: Optional[str] = None,
) -> dict:
    """
    Backend ingestion helper: chunk + index all PDFs under a directory.

    This uses the same shared vector index as on-screen ingestion.
    """
    if not directory or not os.path.isdir(directory):
        raise NotADirectoryError(f"Not a directory: {directory}")

    pdf_paths: list[str] = []
    if recursive:
        for root, _, files in os.walk(directory):
            for f in files:
                if f.lower().endswith(".pdf"):
                    pdf_paths.append(os.path.join(root, f))
    else:
        for f in os.listdir(directory):
            if f.lower().endswith(".pdf"):
                pdf_paths.append(os.path.join(directory, f))

    return chunk_and_index_pdfs(
        pdf_paths=pdf_paths,
        thread_id=thread_id,
        search_k=search_k,
        persist_dir=persist_dir,
    )