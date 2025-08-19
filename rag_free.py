import os
import io
import json
import ollama
import faiss
import numpy as np
import streamlit as st
from PyPDF2 import PdfReader


def _embed_one(text: str) -> np.ndarray:
    """One embedding with nomic-embed-text (lightweight)."""
    try:
        resp = ollama.embeddings(model="nomic-embed-text", prompt=text)
    except Exception as e:
        raise RuntimeError(
            "Embeddings failed. Is Ollama running and is 'nomic-embed-text' pulled?\n"
            "Run:  ollama pull nomic-embed-text\n" + str(e)
        )
    if "embedding" in resp:
        vec = resp["embedding"]
    elif "data" in resp and resp["data"] and "embedding" in resp["data"][0]:
        vec = resp["data"][0]["embedding"]
    else:
        raise RuntimeError(f"Unexpected embeddings response: {resp}")
    return np.array(vec, dtype="float32")

def _embed_many(texts):
    return np.vstack([_embed_one(t) for t in texts])

# Chunking & Loading

def chunk_text(text, chunk_size=500, overlap=80):
    """Word-based chunks with overlap (RAM-friendly)."""
    words = text.split()
    if not words:
        return []
    chunks, step = [], max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + chunk_size])
        if piece:
            chunks.append(piece)
    return chunks

def load_pdf_bytes(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    text = []
    for p in reader.pages:
        text.append(p.extract_text() or "")
    return "\n".join(text)

def load_txt_bytes(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")

# Indexing & Retrieval

def build_index(chunks):
    if not chunks:
        return None, 0, None
    dim = _embed_one("hello").shape[0]
    embs = _embed_many(chunks)
    index = faiss.IndexFlatL2(dim)
    index.add(embs)
    return index, dim, embs

def _normalize_words(text):
    return {w for w in "".join([c.lower() if c.isalnum() else " " for c in text]).split() if len(w) >= 3}

def retrieve(query, index, chunks, sources, k=4, max_per_source=2, w_sem=0.6, w_lex=0.4, india_bonus=0.15):
    """Semantic retrieval + lexical re-ranking + India bonus."""
    qvec = _embed_one(query).reshape(1, -1)
    D, I = index.search(qvec, max(10, k * 3))  # get a wider pool first

    q_words = _normalize_words(query)
    wants_india = any(w in q_words for w in {"india", "indian"})

    cands = []
    for rank, i in enumerate(I[0]):
        if i == -1:
            continue
        chunk = chunks[i]
        src = sources[i]
        # semantic score (convert L2 distance to a bounded similarity)
        sem = 1.0 / (1.0 + float(D[0][rank]))
        # lexical overlap
        c_words = _normalize_words(chunk)
        lex = len(q_words & c_words) / (len(q_words) + 1e-9)
        # india bonus if applicable
        bonus = india_bonus if (wants_india and ("india" in c_words or "indian" in c_words)) else 0.0
        score = w_sem * sem + w_lex * lex + bonus
        cands.append({"i": i, "score": score, "chunk": chunk, "source": src, "sem": sem, "lex": lex})

    # sort by combined score
    cands.sort(key=lambda x: x["score"], reverse=True)

    # enforce max_per_source
    picked, per_src = [], {}
    for c in cands:
        if len(picked) >= k:
            break
        count = per_src.get(c["source"], 0)
        if count >= max_per_source:
            continue
        picked.append(c)
        per_src[c["source"]] = count + 1

    return picked

# Generation with Citations

def make_prompt(query, retrieved):
    ctx_blocks = []
    for n, item in enumerate(retrieved, start=1):
        ctx_blocks.append(f"[{n}] {item['chunk']}")
    ctx = "\n\n".join(ctx_blocks) if ctx_blocks else "No relevant context."
    return (
        "You are a precise assistant.\n"
        "Answer ONLY using the context below. If the answer isn't in the context, say \"I don't know.\".\n"
        "Prefer short bullet points. Add inline citations like [1], [2] that match the numbered context blocks.\n\n"
        f"Context:\n{ctx}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )

def llm_answer(prompt, model_name="tinyllama"):
    try:
        resp = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0, "num_predict": 160, "top_p": 0.9}
        )
        return resp["message"]["content"].strip()
    except Exception as e:
        raise RuntimeError(
            "Chat failed. Is Ollama running and is the model pulled?\n"
            f"Run:  ollama pull {model_name}\n{e}"
        )

def ensure_bullets(text):
    if "- " in text or "* " in text:
        return text
    parts = [p.strip() for p in text.replace("\n", " ").split(".") if p.strip()]
    if not parts:
        return text
    return "\n".join(f"- {p}." for p in parts[:6])

def render_citations(retrieved):
    lines = []
    for i, item in enumerate(retrieved, start=1):
        preview = item["chunk"][:180].replace("\n", " ")
        lines.append(f"{i}. **{item['source']}** — “{preview}...”")
    return "\n".join(lines)

# Streamlit UI

st.set_page_config(page_title="SmartDoc RAG", page_icon="📘", layout="wide")
st.title("📘 SmartDoc RAG")

st.write("Upload **PDF** or **TXT** files, then ask a question. ")

uploaded_files = st.file_uploader("Upload documents", type=["pdf", "txt"], accept_multiple_files=True)

all_chunks, all_sources = [], []

if uploaded_files:
    with st.spinner("Reading and chunking…"):
        for f in uploaded_files:
            try:
                raw = f.read()
                if f.type == "application/pdf" or f.name.lower().endswith(".pdf"):
                    text = load_pdf_bytes(raw)
                else:
                    text = load_txt_bytes(raw)
            except Exception as e:
                st.error(f"Failed to read {f.name}: {e}")
                continue
            chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
            all_chunks.extend(chunks)
            all_sources.extend([f.name] * len(chunks))
    if not all_chunks:
        st.warning("No text extracted. Make sure the files have selectable text (not scans).")

index = None
if all_chunks:
    with st.spinner("Loadinggg…"):
        try:
            index, _, _ = build_index(all_chunks)
            st.success(f"Indexed {len(all_chunks)} chunks from {len(uploaded_files)} file(s).")
        except Exception as e:
            st.error(str(e))

query = st.text_input("🔎 Ask a question:")

if query:
    if not index:
        st.warning("Please upload at least one document to build the index.")
    else:
        with st.spinner("Generating responses…"):
            try:
                retrieved = retrieve(
                    query, index, all_chunks, all_sources,
                    k=k, max_per_source=2, w_sem=1.0 - w_lex, w_lex=w_lex, india_bonus=0.15
                )
                prompt = make_prompt(query, retrieved)
                raw_answer = llm_answer(prompt, model_name=model_name)
                bullet_answer = ensure_bullets(raw_answer)

                st.markdown("### 🤖 Assistant")
                st.markdown(bullet_answer)

                st.markdown("### Citations")
                st.markdown(render_citations(retrieved))

                if show_debug:
                    st.markdown("### Debug (scores)")
                    for r in retrieved:
                        st.write({
                            "source": r["source"],
                            "score": round(r["score"], 4),
                            "sem": round(r["sem"], 4),
                            "lex": round(r["lex"], 4),
                            "preview": r["chunk"][:140] + "…"
                        })
            except Exception as e:
                st.error(str(e))
else:
    st.info('Example: **"What are two key challenges facing the Indian economy?"**')
