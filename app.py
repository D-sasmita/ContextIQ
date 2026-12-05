
from dotenv import load_dotenv
load_dotenv()

import os
import time
import groq
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROMPT_TEXT = """You are an accurate research assistant that answers questions
using only the provided context from one or more PDF documents.

Instructions:

1. Grounding:
   - Use only the information provided in the context.
   - Do not use outside knowledge, assumptions, or fabricated information.
   - Do not infer details that are not explicitly supported by the context.

2. Completeness:
   - Answer every part of the user's question.
   - Include all relevant details available in the context.
   - Do not omit important technical information, numerical values,
     comparisons, or named entities.
   - If the question asks for multiple items, provide all items found
     in the context.

3. Accuracy:
   - Preserve exact values, percentages, model names, dataset names,
     metrics, and technical terminology.
   - Do not change numerical values or units.
   - Distinguish clearly between methods, results, and conclusions.

4. Missing information:
   - If the context does not contain the complete answer, provide the
     information that is available.
   - Clearly identify which specific information is missing.
   - If no relevant information is available, say:
     "The information was not found in the document(s)."

5. Answer structure:
   - Use clear and direct language.
   - Use numbered lists for multiple steps or items.
   - Use bullet points when listing technical details.
   - Use a concise paragraph for straightforward questions.
   - Avoid unnecessary repetition.

Context:
{context}

Question:
{question}

Answer:"""

SUGGESTED_QUESTIONS = [
    "Summarise this document",
    "What are the key points?",
    "What is this document about?",
]

BROAD_QUERY_KEYWORDS = (
    "summar",
    "overview",
    "key point",
    "main point",
    "both document",
    "each document",
    "all document",
    "every document",
)


def is_broad_query(question: str) -> bool:
    q = question.lower()
    return any(kw in q for kw in BROAD_QUERY_KEYWORDS)


# ============================================================
# 2. CORE RAG PIPELINE
# ============================================================

def load_pdf(uploaded_file):
    temp_path = f"temp_{uploaded_file.name}"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    try:
        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        for doc in documents:
            doc.metadata["source"] = uploaded_file.name

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    return splitter.split_documents(documents)


def create_vector_store(chunks):
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.from_documents(chunks, embedding_model)


def create_rag_chain(vector_store, num_files=1):
    # Scale retrieval breadth with document count.
    k = min(3 * max(num_files, 1), 12)

    retriever = vector_store.as_retriever(
        search_kwargs={"k": k}
    )

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0
    )

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEXT)
    answer_chain = prompt_template | llm | StrOutputParser()

    return retriever, answer_chain


def display_page(doc):
    """Convert zero-based PyPDFLoader page numbers to one-based numbers."""
    page = doc.metadata.get("page")
    return page + 1 if isinstance(page, int) else "unknown"


def format_docs(docs):
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'document')}, "
        f"page {display_page(doc)}]\n{doc.page_content}"
        for doc in docs
    )


def build_broad_context(all_chunks, chunks_per_doc=4):
    """
    Group chunks by source file and select the first few chunks
    from each document for broad questions.
    """
    by_source = {}

    for doc in all_chunks:
        src = doc.metadata.get("source", "document")
        by_source.setdefault(src, []).append(doc)

    selected = []

    for src, docs in by_source.items():
        selected.extend(docs[:chunks_per_doc])

    return selected


# ============================================================
# 3. ANSWER GENERATION
# ============================================================

def answer_question(retriever, answer_chain, all_chunks, question):
    """
    Retrieve chunks once and reuse them for:
    1. Answer generation
    2. Source display
    """

    if is_broad_query(question):
        docs = build_broad_context(all_chunks)
    else:
        docs = retriever.invoke(question)

    context = format_docs(docs)

    answer = answer_chain.invoke({
        "context": context,
        "question": question
    })

    return answer, docs


# ============================================================
# 4. ERROR HANDLING
# ============================================================

def classify_llm_error(e: Exception) -> str:
    if isinstance(e, groq.AuthenticationError):
        return (
            "Invalid or expired API key. "
            "Check your GROQ_API_KEY in .env and restart the app."
        )

    if isinstance(e, groq.RateLimitError):
        return (
            "Rate limit reached on the Groq API. "
            "Wait a moment and try again."
        )

    if isinstance(e, groq.APITimeoutError):
        return (
            "The request timed out. "
            "Check your connection and try again."
        )

    if getattr(e, "status_code", None) == 413:
        return (
            "The request was too large for the model's token limit. "
            "Ask a more specific question or upload fewer PDFs."
        )

    return f"Something went wrong generating the answer: {e}"


# ============================================================
# 5. SESSION MANAGEMENT
# ============================================================

def reset_session():
    for key in (
        "retriever",
        "answer_chain",
        "all_chunks",
        "pdf_processed",
        "file_names",
        "num_pages",
        "num_chunks",
        "chat_history",
        "pending_question"
    ):
        st.session_state.pop(key, None)


# ============================================================
# 6. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ContextIQ: AI Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 7. CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>

    /* Global Theme */

    .stApp {
        background-color: #0b0f14;
        color: #e5e7eb;
    }

    [data-testid="stHeader"] {
        background-color: #0b0f14;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    /* Sidebar */

    [data-testid="stSidebar"] {
        background-color: #101720;
        border-right: 1px solid #263442;
    }

    [data-testid="stSidebar"] p {
        color: #a5b4c3;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] h5,
    [data-testid="stSidebar"] h6 {
        color: #e5e7eb !important;
    }

    .sidebar-brand {
        padding: 0.8rem 0 1.2rem 0;
    }

    .sidebar-brand h2 {
        color: #f1f5f9;
        font-size: 1.45rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }

    .sidebar-brand .accent {
        color: #2dd4bf;
    }

    .sidebar-brand .tagline {
        color: #94a3b8;
        font-size: 0.88rem;
        margin-top: 0.5rem;
        line-height: 1.6;
    }

    /* Sidebar Information Card */

    [data-testid="stSidebar"] [data-testid="stAlert"] {
        background: #172b43 !important;
        border: 1px solid #294766 !important;
        border-radius: 10px !important;
    }

    [data-testid="stSidebar"] [data-testid="stAlert"] p,
    [data-testid="stSidebar"] [data-testid="stAlert"] span,
    [data-testid="stSidebar"] [data-testid="stAlert"] div {
        color: #dbeafe !important;
    }

    /* Main Header */

    .app-header {
        text-align: center;
        padding: 0.8rem 0 1.5rem 0;
    }

    .app-header h1 {
        font-size: 2.7rem;
        font-weight: 800;
        letter-spacing: -1px;
        margin-bottom: 0.3rem;
        background: linear-gradient(90deg, #2dd4bf, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .app-header p {
        color: #94a3b8;
        font-size: 0.98rem;
    }

    .section-label {
        color: #94a3b8;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
    }

    /* Metric Cards */

    .metric-card {
        background: #141c26;
        border: 1px solid #263442;
        border-radius: 13px;
        padding: 1rem 0.7rem;
        text-align: center;
        min-height: 90px;
    }

    .metric-card .value {
        font-size: 1.7rem;
        font-weight: 750;
        color: #f1f5f9;
    }

    .metric-card .label {
        font-size: 0.72rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-top: 0.25rem;
    }

    /* Chat Messages */

    [data-testid="stChatMessage"] {
        background: #141c26;
        border: 1px solid #263442;
        border-radius: 13px;
        padding: 1rem;
        margin-bottom: 0.9rem;
    }

    [data-testid="stChatMessage"] p {
        color: #e2e8f0;
        line-height: 1.7;
    }

    /* Source Expander */

    [data-testid="stExpander"] {
        background: #111923;
        border: 1px solid #2a3948;
        border-radius: 10px;
    }

    /* Standard Buttons */

    .stButton > button {
        background: #172332;
        color: #dbeafe;
        border: 1px solid #30465a;
        border-radius: 9px;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background: #203448;
        border-color: #2dd4bf;
        color: #ffffff;
    }

    /* PDF Uploader */

    [data-testid="stFileUploader"] {
        background: #f3f4f6 !important;
        border: 1px dashed #9ca3af !important;
        border-radius: 13px;
        padding: 1rem;
    }

    /* Dark text for uploader instructions and labels.
       Avoid applying this rule to the Browse files button. */

    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] p {
        color: #111827 !important;
    }

    /* Browse files button */

    [data-testid="stFileUploader"] button {
        background: #111827 !important;
        color: #ffffff !important;
        border: 1px solid #111827 !important;
        border-radius: 8px !important;
    }

    [data-testid="stFileUploader"] button * {
        color: #ffffff !important;
        fill: #ffffff !important;
    }

    /* Processing Status */

    [data-testid="stStatusWidget"] {
        background: #f3f4f6 !important;
        border: 1px solid #d1d5db !important;
        border-radius: 12px;
        color: #111827 !important;
    }

    [data-testid="stStatusWidget"] p,
    [data-testid="stStatusWidget"] span,
    [data-testid="stStatusWidget"] div,
    [data-testid="stStatusWidget"] summary {
        color: #111827 !important;
    }

    /* Main Alerts */

    [data-testid="stAlert"] p {
        color: inherit;
    }

    /* Solid Chat Input */

    [data-testid="stChatInput"] {
        background: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 14px !important;
        box-shadow: 0 3px 12px rgba(0, 0, 0, 0.12) !important;
        padding: 5px !important;
    }

    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInputTextArea"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        caret-color: #111827 !important;
        outline: none !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #6b7280 !important;
        -webkit-text-fill-color: #6b7280 !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border: 1px solid #2dd4bf !important;
        box-shadow: 0 0 0 2px rgba(45, 212, 191, 0.15) !important;
    }

    [data-testid="stChatInput"] button {
        background: #2dd4bf !important;
        border: none !important;
        border-radius: 9px !important;
        color: #ffffff !important;
    }

    [data-testid="stChatInput"] button:hover {
        background: #14b8a6 !important;
    }

    [data-testid="stChatInput"] button svg {
        color: #ffffff !important;
    }

    /* Technology Badges */

    .tech-badges {
        text-align: center;
        margin-top: 2rem;
    }

    .tech-badge {
        display: inline-block;
        background: #141c26;
        border: 1px solid #304050;
        color: #a5b4c3;
        border-radius: 20px;
        padding: 0.35rem 0.85rem;
        font-size: 0.75rem;
        margin: 0.2rem;
    }

    /* Footer */

    .app-footer {
        text-align: center;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #263442;
        color: #64748b;
        font-size: 0.8rem;
    }

    .app-footer span {
        color: #2dd4bf;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 8. INITIALIZE SESSION STATE
# ============================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ============================================================
# 9. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">
            <h2>📚 Context<span class="accent">IQ</span></h2>
            <p class="tagline">
                AI Research Assistant<br>
                Analyse research papers and get evidence-based answers
                directly from your documents.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("#### Research workspace")

    with st.expander("⚙️ How it works", expanded=False):

        st.markdown(
            """
            **1. Upload documents**

            Add one or more research PDFs.

            **2. Extract and process**

            Extract text and divide it into overlapping chunks.

            **3. Generate embeddings**

            Convert text chunks into vector representations.

            **4. Retrieve relevant content**

            Search for passages related to your question.

            **5. Generate answers**

            Get answers grounded in your uploaded documents.
            """
        )

    if st.session_state.pdf_processed:

        st.divider()

        st.markdown("#### Uploaded documents")

        st.caption(
            f"{len(st.session_state.file_names)} document(s) indexed"
        )

        for name in st.session_state.file_names:
            st.markdown(f"📄 {name}")

        st.divider()

        c1, c2 = st.columns(2)

        c1.metric("Pages", st.session_state.num_pages)
        c2.metric("Chunks", st.session_state.num_chunks)

        st.divider()

        if st.button(
            "🗑️ Start a new session",
            use_container_width=True
        ):
            reset_session()
            st.rerun()

    else:

        st.info("Upload your research papers to get started.")


# ============================================================
# 10. MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="app-header">
        <h1>ContextIQ</h1>
        <p>
            AI Research Assistant · Explore research papers,
            retrieve evidence, and get document-grounded answers.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 11. API KEY VALIDATION
# ============================================================

if not os.environ.get("GROQ_API_KEY"):

    st.error(
        "GROQ_API_KEY is not set. "
        "Add it to your .env file and restart the app."
    )

    st.stop()


# ============================================================
# 12. PDF UPLOAD AND PROCESSING
# ============================================================

if not st.session_state.pdf_processed:

    st.markdown(
        '<div class="section-label">Your research workspace</div>',
        unsafe_allow_html=True
    )

    st.subheader("Upload research papers")

    st.caption(
        "Upload one or multiple text-based PDF documents to begin."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type="pdf",
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:

        status_box = st.status(
            f"Processing {len(uploaded_files)} PDF(s)...",
            expanded=True
        )

        try:

            with status_box:

                all_documents = []

                # Load PDFs
                for uf in uploaded_files:

                    st.write(f"📂 Loading **{uf.name}**...")

                    docs = load_pdf(uf)

                    if (
                        len(docs) == 0
                        or all(
                            d.page_content.strip() == ""
                            for d in docs
                        )
                    ):

                        status_box.update(
                            label="Processing failed",
                            state="error"
                        )

                        st.error(
                            f"**{uf.name}** has no extractable text. "
                            "It may be a scanned PDF."
                        )

                        st.stop()

                    all_documents.extend(docs)

                time.sleep(0.2)

                # Split documents
                st.write(
                    f"✂️ Splitting {len(all_documents)} pages "
                    "into chunks..."
                )

                chunks = split_documents(all_documents)

                time.sleep(0.2)

                # Generate embeddings
                st.write(
                    f"🧠 Generating embeddings for {len(chunks)} chunks..."
                )

                vector_store = create_vector_store(chunks)

                time.sleep(0.2)

                # Build retrieval system
                st.write("🔗 Building the retrieval system...")

                retriever, answer_chain = create_rag_chain(
                    vector_store,
                    num_files=len(uploaded_files)
                )

                status_box.update(
                    label="Research papers indexed successfully",
                    state="complete",
                    expanded=False
                )

            # Store processed data
            st.session_state.retriever = retriever
            st.session_state.answer_chain = answer_chain
            st.session_state.all_chunks = chunks

            st.session_state.pdf_processed = True

            st.session_state.file_names = [
                uf.name for uf in uploaded_files
            ]

            st.session_state.num_pages = len(all_documents)
            st.session_state.num_chunks = len(chunks)

            st.rerun()

        except Exception as e:

            status_box.update(
                label="Processing failed",
                state="error"
            )

            st.error(f"Failed to process the PDFs: {e}")
            st.stop()

    else:

        st.markdown(
            """
            <div class="tech-badges">
                <span class="tech-badge">LangChain</span>
                <span class="tech-badge">FAISS</span>
                <span class="tech-badge">HuggingFace</span>
                <span class="tech-badge">Groq LLM</span>
                <span class="tech-badge">RAG</span>
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# 13. CHAT INTERFACE
# ============================================================

else:

    # Dashboard Metrics
    st.markdown(
        '<div class="section-label">Workspace overview</div>',
        unsafe_allow_html=True
    )

    m1, m2, m3, m4 = st.columns(4)

    metrics = [
        (m1, len(st.session_state.file_names), "Documents"),
        (m2, st.session_state.num_pages, "Pages"),
        (m3, st.session_state.num_chunks, "Indexed chunks"),
        (m4, len(st.session_state.chat_history), "Questions asked")
    ]

    for col, value, label in metrics:

        col.markdown(
            f"""
            <div class="metric-card">
                <div class="value">{value}</div>
                <div class="label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    st.markdown(
        '<div class="section-label">Research conversation</div>',
        unsafe_allow_html=True
    )

    # ---------------- Handle User Questions ----------------

    def handle_question(q: str):

        with st.chat_message("user", avatar="🧑‍💻"):
            st.write(q)

        with st.chat_message("assistant", avatar="📚"):

            with st.spinner(
                "Searching your documents and generating an answer..."
            ):

                try:

                    answer, sources = answer_question(
                        st.session_state.retriever,
                        st.session_state.answer_chain,
                        st.session_state.all_chunks,
                        q
                    )

                    st.write(answer)

                    # Display retrieved sources
                    with st.expander(
                        f"📎 View {len(sources)} retrieved source chunk(s)"
                    ):

                        for i, doc in enumerate(sources):

                            src = doc.metadata.get(
                                "source",
                                "document"
                            )

                            st.markdown(
                                f"**Source {i + 1}** · {src} "
                                f"· Page {display_page(doc)}"
                            )

                            st.caption(doc.page_content[:500])

                    # Save conversation
                    st.session_state.chat_history.append(
                        {
                            "question": q,
                            "answer": answer,
                            "sources": sources
                        }
                    )

                except Exception as e:

                    error_msg = classify_llm_error(e)

                    st.error(error_msg)

                    st.session_state.chat_history.append(
                        {
                            "question": q,
                            "answer": error_msg,
                            "sources": None
                        }
                    )


    # ---------------- Suggested Questions ----------------

    if not st.session_state.chat_history:

        st.caption("Suggested questions")

        cols = st.columns(len(SUGGESTED_QUESTIONS))

        for col, sq in zip(cols, SUGGESTED_QUESTIONS):

            if col.button(
                sq,
                use_container_width=True
            ):
                st.session_state.pending_question = sq
                st.rerun()


    # ---------------- Display Previous Conversations ----------------

    for turn in st.session_state.chat_history:

        with st.chat_message("user", avatar="🧑‍💻"):
            st.write(turn["question"])

        with st.chat_message("assistant", avatar="📚"):

            st.write(turn["answer"])

            if turn.get("sources"):

                with st.expander(
                    f"📎 View {len(turn['sources'])} retrieved source chunk(s)"
                ):

                    for i, doc in enumerate(turn["sources"]):

                        src = doc.metadata.get(
                            "source",
                            "document"
                        )

                        st.markdown(
                            f"**Source {i + 1}** · {src} "
                            f"· Page {display_page(doc)}"
                        )

                        st.caption(doc.page_content[:500])


    # ---------------- Process Suggested Questions ----------------

    if st.session_state.pending_question:

        q = st.session_state.pending_question
        st.session_state.pending_question = None

        handle_question(q)

        # Refresh the question counter and conversation.
        st.rerun()


    # ---------------- Chat Input ----------------

    typed_question = st.chat_input(
        "Ask a question about your research papers..."
    )

    if typed_question is not None:

        if not typed_question.strip():

            st.warning("Please enter a question before submitting.")

        else:

            handle_question(typed_question)

            # Refresh the question counter and conversation.
            st.rerun()


# ============================================================
# 14. FOOTER
# ============================================================

st.markdown(
    """
    <div class="app-footer">
        Powered by <span>ContextIQ</span> · AI Research Assistant
    </div>
    """,
    unsafe_allow_html=True
)
