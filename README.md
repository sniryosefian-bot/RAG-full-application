# Local RAG Application

A full-stack local Retrieval-Augmented Generation (RAG) application that runs entirely on your machine.

## Features

- 📄 **PDF Document Upload** - Upload any PDF and index it for Q&A
- 🧠 **Local Embeddings** - Uses HuggingFace's `all-MiniLM-L6-v2` model
- 💾 **Persistent Storage** - ChromaDB stores vectors in `./chroma_db/` folder
- 🤖 **Local LLM** - Uses Ollama for inference (no API calls)
- 💬 **Chat Interface** - Multi-turn conversation with chat history
- 📖 **Source Citations** - View the exact chunks used to generate answers
- 🔒 **Privacy** - All data stays on your machine

## Prerequisites

### 1. Python 3.9+
Make sure you have Python installed:
```bash
python --version
```

### 2. Ollama
Install Ollama from [https://ollama.ai/](https://ollama.ai/)

After installation, pull a model:
```bash
# Recommended models
ollama pull llama3
# or
ollama pull mistral
```

Start Ollama (usually runs automatically after installation):
```bash
ollama serve
```

## Installation

### 1. Clone/Download the project
```bash
# If you have the files, navigate to the project directory
cd /path/to/project
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** First run will download the embedding model (~90MB).

## Running the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage

1. **Select LLM Model** - Choose from the dropdown or enter a custom model name
2. **Upload PDF** - Use the sidebar to upload your PDF document
3. **Index Document** - Click "Index Document" to process and store the vectors
4. **Ask Questions** - Type your questions in the chat input
5. **View Sources** - Expand "View Source Documents" to see which chunks were used

## Project Structure

```
project/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── chroma_db/          # Vector database storage (created after indexing)
    └── ...             # ChromaDB files
```

## Configuration

Key parameters can be modified in `app.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 1000 | Characters per text chunk |
| `CHUNK_OVERLAP` | 200 | Overlap between chunks |
| `TOP_K_RESULTS` | 3 | Number of chunks to retrieve |
| `EMBEDDING_MODEL_NAME` | all-MiniLM-L6-v2 | HuggingFace embedding model |

## For Assignment Submission

To submit the indexed data:
1. Run the app and index your PDF document
2. The `chroma_db/` folder will contain all vector data
3. Zip the `chroma_db/` folder
4. Upload to Google Drive as required

## Troubleshooting

### "Connection refused" error
- Make sure Ollama is running: `ollama serve`

### "Model not found" error
- Pull the model first: `ollama pull llama3`

### Slow first run
- The HuggingFace embedding model downloads on first use (~90MB)
- This is a one-time download

### PDF not loading
- Ensure the PDF contains extractable text (not just scanned images)
- Try a different PDF to test

## Tech Stack

- **UI**: Streamlit
- **Orchestration**: LangChain
- **Vector DB**: ChromaDB
- **Embeddings**: HuggingFace (all-MiniLM-L6-v2)
- **LLM**: Ollama (llama3/mistral)
- **PDF Loader**: PyPDFLoader

## License

This project is for educational purposes (university assignment).
