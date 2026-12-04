"""
Local RAG (Retrieval-Augmented Generation) Application
======================================================
A full-stack local RAG application using:
- Streamlit for UI
- LangChain for orchestration
- ChromaDB for vector storage
- HuggingFace Embeddings (all-MiniLM-L6-v2)
- Ollama for local LLM inference

Author: [Your Name]
University Assignment
"""

import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# =============================================================================
# CONFIGURATION
# =============================================================================

# Directory for persistent ChromaDB storage
CHROMA_PERSIST_DIR = "./chroma_db"

# Embedding model configuration
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Text splitting configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Number of documents to retrieve
TOP_K_RESULTS = 3

# Available Ollama models (user can also type custom)
DEFAULT_OLLAMA_MODELS = ["llama3", "mistral", "llama2", "codellama", "phi"]

# =============================================================================
# PROMPT TEMPLATE
# =============================================================================
# This prompt strictly constrains the LLM to answer ONLY from the provided context
# to prevent hallucination

RAG_PROMPT_TEMPLATE = """You are a helpful assistant for question-answering tasks.
Use ONLY the following pieces of retrieved context to answer the question.
If the answer is not found in the context, you MUST respond exactly with:
"I cannot answer this based on the provided document."

Do NOT use any prior knowledge. Do NOT make up information.
Be concise and direct in your answer.

Context:
{context}

Question: {question}

Answer:"""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def initialize_embeddings():
    """
    Initialize HuggingFace embeddings model.
    Uses all-MiniLM-L6-v2 which is lightweight and runs locally.
    
    Note: First run will download the model (~90MB).
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},  # Use 'cuda' if GPU available
        encode_kwargs={'normalize_embeddings': True}
    )


def clear_chroma_db():
    """
    Remove all previously indexed chunks.
    Called when a new document is uploaded to replace the old one.

    The collection is deleted through Chroma itself rather than by deleting
    the CHROMA_PERSIST_DIR folder: Chroma keeps one open client per folder
    for the whole process, so deleting the files underneath it leaves that
    client writing to a database that no longer exists
    ("attempt to write a readonly database").
    """
    vectorstore = st.session_state.get("vectorstore")
    if vectorstore is None and os.path.isdir(CHROMA_PERSIST_DIR):
        vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=st.session_state.embeddings
        )

    if vectorstore is not None:
        vectorstore.delete_collection()
        st.sidebar.success("Previous vector store cleared.")

    st.session_state.vectorstore = None


def format_docs(docs):
    """
    Format retrieved documents into a single string for the prompt context.
    """
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# =============================================================================
# INGESTION PIPELINE
# =============================================================================
# This section handles: PDF loading → Text splitting → Embedding → Vector storage

def ingest_document(uploaded_file, embeddings):
    """
    INGESTION PROCESS:
    1. Save uploaded PDF to a temporary file (PyPDFLoader requires file path)
    2. Load PDF and extract text from all pages
    3. Split text into chunks using RecursiveCharacterTextSplitter
    4. Generate embeddings for each chunk using HuggingFace model
    5. Store vectors in ChromaDB with disk persistence
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        embeddings: HuggingFace embeddings model instance
        
    Returns:
        Chroma: Vector store instance with indexed documents
    """
    
    # Step 1: Save uploaded file temporarily
    # PyPDFLoader requires a file path, not a file object
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    
    try:
        # Step 2: Load PDF using PyPDFLoader
        # This extracts text from each page of the PDF
        st.sidebar.info("📄 Loading PDF...")
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        
        if not documents:
            st.sidebar.error("No content could be extracted from the PDF.")
            return None
            
        st.sidebar.info(f"📑 Loaded {len(documents)} page(s)")
        
        # Step 3: Split documents into chunks
        # RecursiveCharacterTextSplitter tries to split on natural boundaries
        # (paragraphs, sentences, words) while respecting chunk size
        st.sidebar.info("✂️ Splitting into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]  # Priority order for splitting
        )
        chunks = text_splitter.split_documents(documents)
        st.sidebar.info(f"📦 Created {len(chunks)} chunks")
        
        # Step 4 & 5: Create embeddings and store in ChromaDB
        # Chroma.from_documents handles both embedding generation and storage
        st.sidebar.info("🧠 Generating embeddings and storing in ChromaDB...")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_PERSIST_DIR
        )
        
        st.sidebar.success(f"✅ Successfully indexed {len(chunks)} chunks!")
        return vectorstore
        
    finally:
        # Clean up temporary file
        os.unlink(tmp_path)


def load_existing_vectorstore(embeddings):
    """
    Load an existing ChromaDB vector store from disk.
    Used when the app restarts but data was previously indexed.
    
    Args:
        embeddings: HuggingFace embeddings model instance
        
    Returns:
        Chroma or None: Vector store if exists, None otherwise
    """
    if os.path.exists(CHROMA_PERSIST_DIR) and os.listdir(CHROMA_PERSIST_DIR):
        vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embeddings
        )
        # After "Clear All Data" the folder still exists but holds no chunks
        if vectorstore._collection.count() > 0:
            return vectorstore
    return None


# =============================================================================
# RETRIEVAL AND GENERATION PIPELINE
# =============================================================================
# This section handles: Query → Retrieval → Context building → LLM generation

def get_rag_chain(vectorstore, llm):
    """
    RETRIEVAL PROCESS:
    1. User asks a question
    2. Question is embedded and compared against stored vectors
    3. Top K most similar chunks are retrieved
    4. Retrieved chunks form the "context" for the LLM
    5. LLM generates answer constrained to the context
    
    Args:
        vectorstore: ChromaDB vector store with indexed documents
        llm: ChatOllama LLM instance
        
    Returns:
        Chain: LangChain RAG chain for question answering
    """
    # Create retriever that fetches top K relevant documents
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RESULTS}
    )
    
    # Build the RAG chain using LangChain Expression Language (LCEL)
    # This chain: retrieves docs → formats them → builds prompt → calls LLM
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    
    return rag_chain, retriever


def get_response_with_sources(question, vectorstore, llm):
    """
    Get answer to question along with source documents.
    
    Args:
        question: User's question string
        vectorstore: ChromaDB vector store
        llm: ChatOllama LLM instance
        
    Returns:
        tuple: (answer string, list of source documents)
    """
    # Get the RAG chain and retriever
    rag_chain, retriever = get_rag_chain(vectorstore, llm)
    
    # Retrieve source documents for display
    source_docs = retriever.invoke(question)
    
    # Generate answer using the RAG chain
    answer = rag_chain.invoke(question)
    
    return answer, source_docs


# =============================================================================
# STREAMLIT UI
# =============================================================================

def main():
    """Main Streamlit application."""
    
    # Page configuration
    st.set_page_config(
        page_title="Local RAG Application",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 Local RAG Application")
    st.markdown("*Upload a PDF and ask questions - powered by local LLMs*")
    
    # -------------------------------------------------------------------------
    # Initialize Session State
    # -------------------------------------------------------------------------
    # Session state persists across Streamlit reruns
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    
    if "embeddings" not in st.session_state:
        # Initialize embeddings once and reuse
        with st.spinner("Loading embedding model... (first time may download ~90MB)"):
            st.session_state.embeddings = initialize_embeddings()
    
    if "current_file" not in st.session_state:
        st.session_state.current_file = None
    
    # -------------------------------------------------------------------------
    # Sidebar: Configuration and File Upload
    # -------------------------------------------------------------------------
    
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Ollama model selection
        st.subheader("🤖 LLM Model")
        model_option = st.selectbox(
            "Select Ollama Model:",
            options=DEFAULT_OLLAMA_MODELS,
            index=0,
            help="Make sure this model is pulled in Ollama"
        )
        
        custom_model = st.text_input(
            "Or enter custom model name:",
            placeholder="e.g., llama3:70b",
            help="Type a model name if not in the list above"
        )
        
        # Use custom model if provided, otherwise use selected
        selected_model = custom_model if custom_model else model_option
        
        # Initialize LLM
        try:
            llm = ChatOllama(
                model=selected_model,
                temperature=0,  # Deterministic outputs for consistency
            )
            st.success(f"✅ Using model: `{selected_model}`")
        except Exception as e:
            st.error(f"Error initializing Ollama: {e}")
            st.info("Make sure Ollama is running: `ollama serve`")
            llm = None
        
        st.divider()
        
        # File upload section
        st.subheader("📄 Document Upload")
        uploaded_file = st.file_uploader(
            "Upload a PDF file",
            type=["pdf"],
            help="Upload a PDF document to index and query"
        )
        
        # Process uploaded file
        if uploaded_file is not None:
            # Check if this is a new file
            if st.session_state.current_file != uploaded_file.name:
                st.info(f"New file detected: {uploaded_file.name}")
                
                if st.button("🔄 Index Document", type="primary"):
                    # Clear previous data (Replace strategy)
                    clear_chroma_db()
                    st.session_state.chat_history = []  # Clear chat for new document
                    
                    # Ingest the new document
                    with st.spinner("Indexing document..."):
                        vectorstore = ingest_document(
                            uploaded_file,
                            st.session_state.embeddings
                        )
                        
                        if vectorstore:
                            st.session_state.vectorstore = vectorstore
                            st.session_state.current_file = uploaded_file.name
                            st.rerun()
            else:
                st.success(f"✅ Indexed: {uploaded_file.name}")
        
        # Try to load existing vectorstore on startup
        if st.session_state.vectorstore is None:
            existing_vs = load_existing_vectorstore(st.session_state.embeddings)
            if existing_vs:
                st.session_state.vectorstore = existing_vs
                st.info("📂 Loaded existing vector store from disk")
        
        st.divider()
        
        # Clear data button
        if st.button("🗑️ Clear All Data"):
            clear_chroma_db()
            st.session_state.vectorstore = None
            st.session_state.chat_history = []
            st.session_state.current_file = None
            st.success("All data cleared!")
            st.rerun()
        
        # Info section
        st.divider()
        st.subheader("ℹ️ Info")
        st.markdown(f"""
        - **Embedding Model:** `{EMBEDDING_MODEL_NAME}`
        - **Chunk Size:** {CHUNK_SIZE}
        - **Chunk Overlap:** {CHUNK_OVERLAP}
        - **Top K Results:** {TOP_K_RESULTS}
        - **Vector DB:** ChromaDB (Persistent)
        - **Storage:** `{CHROMA_PERSIST_DIR}/`
        """)
    
    # -------------------------------------------------------------------------
    # Main Chat Interface
    # -------------------------------------------------------------------------
    
    # Display chat history
    for message in st.session_state.chat_history:
        if isinstance(message, dict):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show sources for assistant messages
                if message["role"] == "assistant" and "sources" in message:
                    with st.expander("📖 View Source Documents"):
                        for i, source in enumerate(message["sources"], 1):
                            st.markdown(f"**Source {i}** (Page {source.get('page', 'N/A')})")
                            st.text(source.get("content", "No content available"))
                            st.divider()
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your document..."):
        
        # Check if document is indexed
        if st.session_state.vectorstore is None:
            st.warning("⚠️ Please upload and index a PDF document first!")
            st.stop()
        
        # Check if LLM is available
        if llm is None:
            st.error("❌ Ollama is not available. Please start Ollama and refresh.")
            st.stop()
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Add to chat history
        st.session_state.chat_history.append({
            "role": "user",
            "content": prompt
        })
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Get answer and source documents
                    answer, source_docs = get_response_with_sources(
                        prompt,
                        st.session_state.vectorstore,
                        llm
                    )
                    
                    # Display answer
                    st.markdown(answer)
                    
                    # Prepare sources for display and storage
                    sources_data = []
                    for doc in source_docs:
                        sources_data.append({
                            "content": doc.page_content,
                            "page": doc.metadata.get("page", "N/A")
                        })
                    
                    # Display source documents
                    with st.expander("📖 View Source Documents"):
                        for i, source in enumerate(sources_data, 1):
                            st.markdown(f"**Source {i}** (Page {source['page']})")
                            st.text(source["content"])
                            st.divider()
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources_data
                    })
                    
                except Exception as e:
                    error_msg = f"Error generating response: {str(e)}"
                    st.error(error_msg)
                    
                    # Common troubleshooting tips
                    if "connection" in str(e).lower():
                        st.info("💡 Make sure Ollama is running: `ollama serve`")
                    if "model" in str(e).lower():
                        st.info(f"💡 Make sure the model is pulled: `ollama pull {selected_model}`")
    
    # Welcome message when no chat history
    if not st.session_state.chat_history:
        st.info("""
        👋 **Welcome to the Local RAG Application!**
        
        **Getting Started:**
        1. Make sure Ollama is running (`ollama serve`)
        2. Upload a PDF document using the sidebar
        3. Click "Index Document" to process it
        4. Ask questions about your document!
        
        *All processing happens locally on your machine - no data leaves your computer.*
        """)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
