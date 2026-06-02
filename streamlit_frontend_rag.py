import streamlit as st
# from langgraph_database_backend import chatbot, retrieve_all_threads
from langgraph_rag_backend import (
    chatbot,
    ingest_pdf,
    ingest_pdfs_from_directory,
    delete_pdf,
    retrieve_all_threads,
    thread_document_metadata,
    rag_tool,
    get_shared_metadata,
    load_vector_index,
)
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import uuid
import os
import time

#********************************Utility Functions***************************************

def generate_threadid():
    thread_id = uuid.uuid4()
    return thread_id

def reset_chat():
    st.session_state['message_history'] = []
    st.session_state['thread_id'] = generate_threadid()
    add_thread(st.session_state['thread_id'])

def add_thread(thread_id):
    if thread_id not in [t['thread_id'] for t in st.session_state['chat_threads']]:
        st.session_state['chat_threads'].append({'thread_id': thread_id, 'title': 'Untitled Conversation'})

def load_conversation(thread_id):
    return chatbot.get_state(config = {'configurable':{'thread_id': thread_id}}).values.get('messages', [])

#********************************Session Management***************************************

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_threadid()

if 'chat_threads' not in st.session_state:
    thread_ids = retrieve_all_threads()  # returns set
    st.session_state['chat_threads'] = [
        {"thread_id": t_id, "title": "Untitled Conversation"}
        for t_id in thread_ids
    ]
    # st.session_state['chat_threads'] = retrieve_all_threads()
if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

add_thread(st.session_state['thread_id'])
thread_key = str(st.session_state["thread_id"])
# Use global session state for ingested docs so they are accessible across all threads
ingested_docs = st.session_state["ingested_docs"]
threads = st.session_state["chat_threads"][::-1]
selected_thread = None



# *********************************Sidebar UI***************************************

st.sidebar.title("Langgraph Chatbot")
st.sidebar.markdown(f"**Thread ID:** `{thread_key}`")

# -------- Backend auto-ingestion (folder PDFs) --------
if "backend_ingested" not in st.session_state:
    st.session_state["backend_ingested"] = False
if "index_mode" not in st.session_state:
    st.session_state["index_mode"] = None  # "loaded" | "built" | None
if "pdf_dir" not in st.session_state:
    st.session_state["pdf_dir"] = os.getenv("PDF_FOLDER", "pdfs")
if "persist_dir" not in st.session_state:
    st.session_state["persist_dir"] = os.getenv("FAISS_PERSIST_DIR", "faiss_index")
if "index_init_seconds" not in st.session_state:
    st.session_state["index_init_seconds"] = None

backend_pdf_dir = st.session_state["pdf_dir"]
persist_dir = st.session_state["persist_dir"]

# Make paths stable regardless of Streamlit cwd
app_dir = os.path.dirname(os.path.abspath(__file__))
if not os.path.isabs(backend_pdf_dir):
    backend_pdf_dir = os.path.join(app_dir, backend_pdf_dir)
if not os.path.isabs(persist_dir):
    persist_dir = os.path.join(app_dir, persist_dir)

if not st.session_state["backend_ingested"]:
    # Prefer loading a persisted FAISS index. If missing, build from PDFs folder and persist.
    with st.sidebar.status("Preparing document index…", expanded=True) as status_box:
        t0 = time.perf_counter()
        try:
            if os.path.isdir(persist_dir):
                load_vector_index(persist_dir)
                ingested_docs.update(get_shared_metadata())
                st.session_state["index_mode"] = "loaded"
                status_box.update(label=f"✅ Loaded FAISS index from `{persist_dir}`", state="complete", expanded=False)
            else:
                if os.path.isdir(backend_pdf_dir):
                    ingest_pdfs_from_directory(
                        backend_pdf_dir,
                        recursive=True,
                        thread_id=thread_key,
                        persist_dir=persist_dir,
                    )
                    ingested_docs.update(get_shared_metadata())
                    st.session_state["index_mode"] = "built"
                    status_box.update(
                        label=f"✅ Indexed PDFs from `{backend_pdf_dir}` and saved to `{persist_dir}`",
                        state="complete",
                        expanded=False,
                    )
                else:
                    st.session_state["index_mode"] = None
                    status_box.update(label="⚠️ No backend PDFs indexed", state="complete", expanded=False)
                    st.sidebar.warning(f"No backend PDF folder found at `{backend_pdf_dir}`.")
                    st.sidebar.caption("Create that folder or set env var `PDF_FOLDER` to your PDFs directory.")
        except Exception as e:
            status_box.update(label="❌ Failed to prepare index", state="error", expanded=True)
            st.sidebar.error(f"Index init error: {e}")
        finally:
            st.session_state["index_init_seconds"] = round(time.perf_counter() - t0, 2)
            st.session_state["backend_ingested"] = True
            st.rerun()

if st.session_state.get("index_mode"):
    mode = st.session_state["index_mode"]
    secs = st.session_state.get("index_init_seconds")
    st.sidebar.caption(
        f"Index mode: **{mode}**"
        + (f" (init {secs}s)" if secs is not None else "")
        + f" | pdf_dir=`{backend_pdf_dir}` | persist_dir=`{persist_dir}`"
    )

if st.sidebar.button("New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

if ingested_docs:
    st.sidebar.subheader("Ingested PDFs")
    for filename, summary in list(ingested_docs.items()):
        col1, col2 = st.sidebar.columns([0.8, 0.2])
        col1.text(f"📄 {filename}")
        if col2.button("🗑️", key=f"del_{filename}"):
            # If index was loaded from disk, we rebuild from the PDFs folder so deletes remain consistent.
            if st.session_state.get("index_mode") == "loaded":
                pdf_path = os.path.join(st.session_state["pdf_dir"], filename)
                if os.path.isfile(pdf_path):
                    try:
                        os.remove(pdf_path)
                    except OSError as e:
                        st.sidebar.error(f"Failed to delete file from disk: {e}")
                # Rebuild + persist from folder after deletion
                ingest_pdfs_from_directory(
                    st.session_state["pdf_dir"],
                    recursive=True,
                    persist_dir=st.session_state["persist_dir"],
                )
                ingested_docs.clear()
                ingested_docs.update(get_shared_metadata())
            else:
                delete_pdf(filename)
                del ingested_docs[filename]
            st.rerun()
    
    total_docs = sum(m['documents'] for m in ingested_docs.values())
    total_chunks = sum(m['chunks'] for m in ingested_docs.values())
    st.sidebar.success(
        f"Total: {total_chunks} chunks from {total_docs} pages"
    )
else:
    st.sidebar.info("No PDF indexed yet.")

with st.sidebar.expander("Index status (debug)", expanded=False):
    st.json(thread_document_metadata(thread_key))

# -------- On-screen ingestion (multi-upload) --------
uploaded_pdfs = st.sidebar.file_uploader(
    "Upload one or more PDFs to index now",
    type=["pdf"],
    accept_multiple_files=True,
)
if uploaded_pdfs:
    for uploaded_pdf in uploaded_pdfs:
        if uploaded_pdf.name in ingested_docs:
            continue
        with st.sidebar.status(f"Indexing {uploaded_pdf.name}…", expanded=False):
            summary = ingest_pdf(
                uploaded_pdf.getvalue(),
                thread_id=thread_key,
                filename=uploaded_pdf.name,
            )
            ingested_docs[uploaded_pdf.name] = summary
    st.rerun()
st.sidebar.header("My Conversations")

# st.sidebar.text(st.session_state['thread_id'])

for thread in st.session_state['chat_threads'][::-1]:
    if st.sidebar.button(thread['title'], key=str(thread['thread_id'])):
        st.session_state['thread_id'] = thread['thread_id']
        messages = load_conversation(thread['thread_id'])

        temp_message_history = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = 'user'
            else:
                role = 'assistant'
            temp_message_history.append({'role': role, 'content': msg.content})

        st.session_state['message_history'] = temp_message_history

#********************************Main Chat UI***************************************

config = {'configurable':{'thread_id':st.session_state['thread_id']}}

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input("Type here...")

with st.expander("Test PDF retrieval (debug)", expanded=False):
    test_query = st.text_input(
        "Ask a retrieval-only question (no LLM)",
        placeholder="e.g. What is the policy cancellation period?",
    )
    if st.button("Run retrieval test"):
        if not test_query.strip():
            st.warning("Enter a query first.")
        else:
            result = rag_tool.invoke({"query": test_query, "thread_id": thread_key})
            st.write("Result")
            st.json(result)

if user_input:
    st.session_state['message_history'].append({'role':'user','content':user_input})
    for t in st.session_state['chat_threads']:
        if t['thread_id'] == st.session_state['thread_id'] and t['title'] == "Untitled Conversation":
            t['title'] = user_input[:40]
    with st.chat_message('user'):
        st.text(user_input)

    # reset per-turn so we don't show stale source info
    st.session_state.pop("last_answer_source", None)

    with st.chat_message('assistant'):
        def ai_only_message():
            # return st.write_stream(
            for chunk,metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config = config,
                stream_mode = 'messages'
            ):
                if isinstance(chunk, AIMessage):
                    if chunk.additional_kwargs and "semantic_cache_hit" in chunk.additional_kwargs:
                        st.session_state["last_answer_source"] = chunk.additional_kwargs
                    yield chunk.content
        
    ai_message = st.write_stream(ai_only_message())
    st.session_state['message_history'].append({'role':'assistant','content':ai_message})
    if "last_answer_source" in st.session_state:
        src = st.session_state["last_answer_source"]
        if src.get("semantic_cache_hit") is True:
            matched = src.get("semantic_cache_matched_query")
            score = src.get("semantic_cache_score")
            created_at = src.get("semantic_cache_created_at")
            extra = []
            if matched:
                extra.append(f"matched=`{matched}`")
            if created_at:
                extra.append(f"created_at={created_at}")
            extra_s = (", " + ", ".join(extra)) if extra else ""
            st.caption(f"Answer source: cache (score={score:.3f}){extra_s}")
        elif src.get("semantic_cache_hit") is False:
            st.caption("Answer source: LLM/tools (not from semantic cache)")





# st.chat_message is used to display the messages in the chat interface. We use it to display both the user's input and the assistant's response. The role parameter is set to 'user' for user messages and 'assistant' for assistant messages, which helps to differentiate them in the chat interface.  

# st.text is used to display the content of the messages in the chat interface. 

# st.chat_input is used to create an input field for the user to type their messages.

# st.write_stream is used to stream the response from the chatbot in real-time. It takes a generator expression that yields the content of each chunk as it is received from the chatbot's stream method. The stream_mode is set to 'messages' to indicate that we want to receive the response in message format. The ai_message variable will hold the final content of the assistant's response after the streaming is complete.

# st.session_state is used to maintain the state of the chat history across interactions. We store the message history in st.session_state['message_history'], which allows us to persist the conversation history as the user interacts with the chatbot. This way, we can display the entire conversation history in the chat interface and ensure that it is preserved even when new messages are added.




