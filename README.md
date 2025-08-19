# 🔎 RAG Explorer – Retrieval Augmented Generation with Ollama + Streamlit

RAG Explorer is a lightweight Retrieval Augmented Generation (RAG) system powered by **Ollama**, **TinyLLaMA**, and **Streamlit**.  
Upload PDFs, chunk and embed them with `nomic-embed-text`, and chat with your documents.  
The system retrieves relevant chunks and provides **citations** in responses.

---

## 🚀 Features
- 📂 Upload PDFs directly from the UI  
- 🧩 Automatic text chunking for long documents  
- 📖 RAG pipeline with context-aware responses  
- 📌 Citations (shows which document chunks were used)  
- 🎨 Streamlit web interface  
- ⚡ Lightweight (works with TinyLLaMA – RAM friendly)  

---

## 🛠️ Tech Stack
- [Python 3.11+](https://www.python.org/)  
- [Streamlit](https://streamlit.io/) – Web app UI  
- [Ollama](https://ollama.ai/) – Local LLM inference  
- `nomic-embed-text` – Embeddings model  
- FAISS – Vector database for retrieval  
- PyPDF2 – PDF text extraction  

---

## 📦 Installation

1. Clone this repo:
   ```
   git clone https://github.com/your-username/rag-explorer.git
   cd rag-explorer
   
2. Install Python dependencies:
   ```
   pip install -r requirements.txt
  
3. Pull required Ollama models:
   ```
   ollama pull tinyllama
   ollama pull nomic-embed-text


▶️ Running the App
   ```
   python -m streamlit run rag_free.py
   ```

Then open the URL Streamlit gives you (usually http://localhost:8501).
