import os
import requests
import streamlit as st

from dotenv import load_dotenv

from core.github_loader import GitHubLoader
from core.code_chunker import create_code_chunks
from core.embeddings import CodeEmbeddingModel
from core.vector_store import FAISSVectorStore
from core.hybrid_retriever import HybridRetriever
from core.reranker import CodeReranker
from core.llm import GroqLLM

from utils.file_filter import should_include_file


# ==========================================
# Load Environment Variables
# ==========================================

load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ==========================================
# Session State
# ==========================================

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None

if "hybrid_retriever" not in st.session_state:
    st.session_state.hybrid_retriever = None

if "reranker" not in st.session_state:
    st.session_state.reranker = None

if "repo_loaded" not in st.session_state:
    st.session_state.repo_loaded = False

if "repo_name" not in st.session_state:
    st.session_state.repo_name = ""


# ==========================================
# Get Repository Files
# ==========================================

def get_repository_files(repo_url):

    parts = repo_url.rstrip("/").split("/")

    if len(parts) < 5:

        raise ValueError(
            "Invalid GitHub repository URL"
        )

    owner = parts[-2]
    repo = parts[-1]

    url = (
        f"https://api.github.com/repos/"
        f"{owner}/{repo}/git/trees/main"
        f"?recursive=1"
    )

    headers = {
        "Accept": "application/vnd.github+json"
    }

    if GITHUB_TOKEN:

        headers["Authorization"] = (
            f"Bearer {GITHUB_TOKEN}"
        )

    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )

    if response.status_code != 200:

        raise Exception(
            f"GitHub API Error: "
            f"{response.status_code}"
        )

    data = response.json()

    files = []

    for item in data.get("tree", []):

        if item.get("type") == "blob":

            files.append(
                item.get("path")
            )

    return owner, repo, files


# ==========================================
# Streamlit Configuration
# ==========================================

st.set_page_config(
    page_title="RepoMind",
    page_icon="🧠",
    layout="wide"
)

# ==========================================
# Dark Professional UI
# ==========================================

st.markdown(
    '''
    <style>
    .stApp {
        background:
            radial-gradient(circle at 10% 0%, rgba(124, 58, 237, 0.16), transparent 32%),
            radial-gradient(circle at 90% 10%, rgba(6, 182, 212, 0.10), transparent 28%),
            linear-gradient(135deg, #050816 0%, #0b1020 50%, #111827 100%);
        color: #f8fafc;
    }

    .main .block-container {
        max-width: 1400px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #070b18 0%, #0d1324 100%);
        border-right: 1px solid #1e293b;
    }

    section[data-testid="stSidebar"] * {
        color: #e2e8f0;
    }

    .repomind-title {
        font-size: 48px;
        font-weight: 800;
        letter-spacing: -1px;
        margin-bottom: 4px;
        background: linear-gradient(90deg, #ffffff, #c4b5fd, #67e8f9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .repomind-subtitle {
        color: #94a3b8;
        font-size: 17px;
        margin-bottom: 22px;
    }

    h1, h2, h3, h4 {
        color: #f8fafc !important;
    }

    .stTextInput label {
        color: #cbd5e1 !important;
        font-weight: 600;
    }

    .stTextInput input {
        background: #0f172a !important;
        color: #f8fafc !important;
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
    }

    .stTextInput input:focus {
        border-color: #8b5cf6 !important;
        box-shadow: 0 0 0 1px #8b5cf6 !important;
    }

    .stTextInput input::placeholder {
        color: #64748b !important;
    }

    .stButton > button {
        width: 100%;
        min-height: 46px;
        border-radius: 12px;
        border: 1px solid #6d28d9;
        background: linear-gradient(135deg, #7c3aed, #5b21b6);
        color: #ffffff;
        font-weight: 700;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        border-color: #a78bfa;
        background: linear-gradient(135deg, #8b5cf6, #6d28d9);
    }

    [data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid #29364d;
        border-radius: 15px;
        padding: 16px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.20);
    }

    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
    }

    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }

    [data-testid="stExpander"] {
        background: #0b1120 !important;
        border: 1px solid #263248 !important;
        border-radius: 13px !important;
    }

    [data-testid="stExpander"] summary {
        color: #e2e8f0 !important;
    }

    /* Force Streamlit code areas to stay dark */
    [data-testid="stCodeBlock"],
    .stCodeBlock,
    pre,
    [data-testid="stCodeBlock"] pre,
    [data-testid="stCodeBlock"] code {
        background: #020617 !important;
        color: #e2e8f0 !important;
        border-radius: 12px !important;
    }

    [data-testid="stCodeBlock"] {
        border: 1px solid #263248 !important;
        box-shadow: none !important;
    }

    [data-testid="stCodeBlock"] span {
        background: transparent !important;
    }

    [data-testid="stAlert"] {
        border-radius: 12px !important;
    }

    hr {
        border-color: #263248 !important;
    }
    </style>
    ''',
    unsafe_allow_html=True
)



st.markdown(
    '<div class="repomind-title">🧠 RepoMind</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="repomind-subtitle">'
    'Advanced GitHub Repository RAG Assistant'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# Repository URL
# ==========================================

repo_url = st.text_input(
    "Enter GitHub Repository URL",
    placeholder=(
        "https://github.com/"
        "username/repository"
    )
)


# ==========================================
# Analyze Repository
# ==========================================

if st.button(
    "🔍 Analyze Repository"
):

    if not repo_url:

        st.warning(
            "Please enter a GitHub repository URL."
        )

    else:

        try:

            # ==================================
            # Step 1: Read Repository
            # ==================================

            with st.spinner(
                "Reading GitHub repository..."
            ):

                owner, repo, files = (
                    get_repository_files(
                        repo_url
                    )
                )


            st.success(
                f"Connected to: "
                f"{owner}/{repo}"
            )


            # ==================================
            # GitHub Loader
            # ==================================

            loader = GitHubLoader(
                token=GITHUB_TOKEN
            )


            # ==================================
            # Step 2: Filter Files
            # ==================================

            st.subheader(
                "📁 Repository Analysis"
            )

            filtered_files = []

            for file_path in files:

                if should_include_file(
                    file_path
                ):

                    filtered_files.append(
                        file_path
                    )


            st.write(
                f"Total files found: "
                f"**{len(files)}**"
            )

            st.write(
                f"Useful files: "
                f"**{len(filtered_files)}**"
            )


            with st.expander(
                "📂 View Indexed Files"
            ):

                for file_path in (
                    filtered_files
                ):

                    st.write(
                        f"📄 {file_path}"
                    )


            # ==================================
            # Step 3: Code Chunking
            # ==================================

            st.divider()

            st.subheader(
                "🧩 Code Chunking"
            )

            all_chunks = []

            with st.spinner(
                "Creating code chunks..."
            ):

                for file_path in (
                    filtered_files
                ):

                    content = (
                        loader.get_file_content(
                            owner,
                            repo,
                            file_path
                        )
                    )

                    if content:

                        chunks = (
                            create_code_chunks(
                                content,
                                file_path
                            )
                        )

                        all_chunks.extend(
                            chunks
                        )


            st.success(
                "Code chunking completed!"
            )


            # ==================================
            # Statistics
            # ==================================

            col1, col2, col3 = (
                st.columns(3)
            )


            with col1:

                st.metric(
                    "Files",
                    len(filtered_files)
                )


            with col2:

                st.metric(
                    "Code Chunks",
                    len(all_chunks)
                )


            with col3:

                total_characters = sum(
                    len(
                        chunk["content"]
                    )
                    for chunk in all_chunks
                )

                st.metric(
                    "Characters",
                    f"{total_characters:,}"
                )


            # ==================================
            # Step 4: Sample Chunks
            # ==================================

            st.divider()

            st.subheader(
                "🔎 Sample Code Chunks"
            )

            sample_chunks = (
                all_chunks[:5]
            )


            for chunk in sample_chunks:

                file_name = (
                    chunk["metadata"]["file"]
                )

                chunk_id = (
                    chunk["metadata"]["chunk_id"]
                )


                with st.expander(
                    f"📄 {file_name} | "
                    f"Chunk {chunk_id}"
                ):

                    st.code(
                        chunk["content"],
                        language="python"
                    )


            # ==================================
            # Step 5: Embeddings
            # ==================================

            st.divider()

            st.subheader(
                "🧠 Creating Code Embeddings"
            )


            with st.spinner(
                "Converting code into embeddings..."
            ):

                embedding_model = (
                    CodeEmbeddingModel()
                )

                chunk_texts = [
                    chunk["content"]
                    for chunk in all_chunks
                ]

                embeddings = (
                    embedding_model
                    .create_embeddings(
                        chunk_texts
                    )
                )


            st.success(
                "Embeddings created successfully!"
            )


            # ==================================
            # Step 6: FAISS
            # ==================================

            st.subheader(
                "🔎 Building FAISS Vector Database"
            )


            with st.spinner(
                "Building vector database..."
            ):

                vector_store = (
                    FAISSVectorStore()
                )

                vector_store.create_index(
                    embeddings,
                    all_chunks
                )


            st.success(
                "FAISS Vector Database "
                "created successfully!"
            )


            # ==================================
            # Step 7: Hybrid Search
            # ==================================

            st.subheader(
                "⚡ Building Hybrid Search"
            )


            with st.spinner(
                "Building semantic + keyword search..."
            ):

                hybrid_retriever = (
                    HybridRetriever(
                        embedding_model,
                        vector_store,
                        all_chunks
                    )
                )


            st.success(
                "Hybrid Search is ready!"
            )


            # ==================================
            # Step 8: FlashRank Reranker
            # ==================================

            st.subheader(
                "🎯 Initializing Reranker"
            )


            with st.spinner(
                "Loading FlashRank reranker..."
            ):

                reranker = CodeReranker()


            st.success(
                "FlashRank Reranker is ready!"
            )


            # ==================================
            # Save to Session State
            # ==================================

            st.session_state.embedding_model = (
                embedding_model
            )

            st.session_state.vector_store = (
                vector_store
            )

            st.session_state.hybrid_retriever = (
                hybrid_retriever
            )

            st.session_state.reranker = (
                reranker
            )

            st.session_state.repo_loaded = True

            st.session_state.repo_name = (
                f"{owner}/{repo}"
            )


            st.success(
                "🚀 Advanced RAG pipeline is ready!"
            )


        except Exception as e:

            st.error(
                f"❌ Error: {e}"
            )


# ==========================================
# Ask RepoMind
# ==========================================

if st.session_state.repo_loaded:

    st.divider()

    st.subheader(
        "💬 Ask RepoMind"
    )


    st.info(
        f"Repository: "
        f"{st.session_state.repo_name}"
    )


    query = st.text_input(
        "Ask a question about the code",
        placeholder=(
            "Example: "
            "Where is RandomForestRegressor used?"
        )
    )


    if st.button(
        "🤖 Ask RepoMind"
    ):

        if not query:

            st.warning(
                "Please enter a question."
            )

        else:

            try:

                # ==================================
                # Step 9: Hybrid Retrieval
                # ==================================

                with st.spinner(
                    "🔎 Finding relevant code..."
                ):

                    candidate_results = (
                        st.session_state
                        .hybrid_retriever
                        .search(
                            query,
                            top_k=10
                        )
                    )


                if not candidate_results:

                    st.warning(
                        "No relevant code found."
                    )

                    st.stop()


                # ==================================
                # Step 10: Reranking
                # ==================================

                with st.spinner(
                    "🎯 Reranking results..."
                ):

                    results = (
                        st.session_state
                        .reranker
                        .rerank(
                            query,
                            candidate_results,
                            top_k=5
                        )
                    )


                # ==================================
                # Show Retrieval Statistics
                # ==================================

                col1, col2 = (
                    st.columns(2)
                )


                with col1:

                    st.metric(
                        "Retrieved Candidates",
                        len(candidate_results)
                    )


                with col2:

                    st.metric(
                        "Final Context",
                        len(results)
                    )


                # ==================================
                # Build Context
                # ==================================

                context_parts = []

                for result in results:

                    file_name = (
                        result["metadata"]["file"]
                    )

                    chunk_id = (
                        result["metadata"]["chunk_id"]
                    )

                    code = result["content"]

                    context_parts.append(
                        f"""
File: {file_name}
Chunk: {chunk_id}

Code:
{code}
"""
                    )


                context = "\n\n".join(
                    context_parts
                )


                # ==================================
                # Groq
                # ==================================

                if not GROQ_API_KEY:

                    st.error(
                        "GROQ_API_KEY not found "
                        "in .env file."
                    )

                    st.stop()


                with st.spinner(
                    "🤖 RepoMind is thinking..."
                ):

                    llm = GroqLLM()

                    answer = (
                        llm.generate_answer(
                            question=query,
                            context=context
                        )
                    )


                # ==================================
                # Final Answer
                # ==================================

                st.subheader(
                    "🤖 RepoMind Answer"
                )

                st.write(
                    answer
                )


                # ==================================
                # Sources
                # ==================================

                st.subheader(
                    "📚 Reranked Sources"
                )


                for index, result in enumerate(
                    results
                ):

                    file_name = (
                        result["metadata"]["file"]
                    )

                    chunk_id = (
                        result["metadata"]["chunk_id"]
                    )


                    with st.expander(
                        f"{index + 1}. "
                        f"{file_name} "
                        f"(Chunk {chunk_id})"
                    ):

                        st.code(
                            result["content"],
                            language="python"
                        )


            except Exception as e:

                st.error(
                    f"❌ Error: {e}"
                )