import os
import io
import pdfplumber
import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import openai

# ---------------- CONFIG ----------------
CHUNK_SIZE = 1000
TOP_K = 6
EMBED_MODEL_NAME = "all-mpnet-base-v2"
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

# ---------------- FUNCTIONS ----------------
@st.cache_resource
def load_model():
    return SentenceTransformer(EMBED_MODEL_NAME)

def extract_pages(pdf_bytes):
    pages = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            pages.append({"page_no": i, "text": text})
    return pages

def chunk_text(pages, chunk_size=CHUNK_SIZE):
    chunks = []
    for p in pages:
        text = p["text"]
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({"page_no": p["page_no"], "text": chunk})
            start = end
    return chunks

@st.cache_data
def embed_texts(_model, texts):
    return _model.encode(texts, show_progress_bar=True, convert_to_numpy=True).astype("float32")

def build_index(embeddings):
    n_neighbors = min(TOP_K, len(embeddings))
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    nn.fit(embeddings)
    return nn

def search_index(nn, query_emb):
    effective_k = min(nn.n_neighbors, len(nn._fit_X))
    distances, indices = nn.kneighbors(query_emb, n_neighbors=effective_k)
    return distances[0], indices[0]

def answer_question(question, retrieved_chunks):
    context = ""
    for i, c in enumerate(retrieved_chunks, start=1):
        context += f"[{i}] (page {c['page_no']})\n{c['text']}\n\n"
    prompt = f"""
You are an AI assistant. Using only the document excerpts below, answer the question.
Cite page numbers like [page X].

Document excerpts:
{context}

Question: {question}
"""
    if not OPENAI_API_KEY:
        return "Set OPENAI_API_KEY to generate answers."
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
            temperature=0.0
        )
        return response["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"OpenAI API error: {e}"

# ---------------- STREAMLIT UI ----------------
st.set_page_config(page_title="RAG PDF QA", layout="wide")
st.title("RAG PDF QA — Ask Questions About Your PDF")

uploaded = st.file_uploader("Upload PDF", type=["pdf"])
question = st.text_input("Type your question here")
process_btn = st.button("Get Answer")

if "chunks" not in st.session_state:
    st.session_state["chunks"] = None
if "embeddings" not in st.session_state:
    st.session_state["embeddings"] = None
if "nn_index" not in st.session_state:
    st.session_state["nn_index"] = None
if "model" not in st.session_state:
    st.session_state["model"] = load_model()

model = st.session_state["model"]

if process_btn and uploaded and question.strip():
    with st.spinner("Extracting PDF..."):
        pages = extract_pages(uploaded.read())
    st.success(f"Extracted {len(pages)} pages.")

    with st.spinner("Chunking text..."):
        chunks = chunk_text(pages)
    st.session_state["chunks"] = chunks
    st.success(f"Created {len(chunks)} text chunks.")

    with st.spinner("Embedding chunks..."):
        embeddings = embed_texts(model, [c["text"] for c in chunks])
    st.session_state["embeddings"] = embeddings

    with st.spinner("Building search index..."):
        nn_index = build_index(embeddings)
    st.session_state["nn_index"] = nn_index
    st.success("Indexing complete!")

    with st.spinner("Searching for answer..."):
        q_emb = model.encode([question], convert_to_numpy=True).astype("float32")
        dists, ids = search_index(nn_index, q_emb)
        retrieved = [chunks[i] for i in ids]

    st.subheader("Answer")
    answer = answer_question(question, retrieved)
    st.markdown(answer)

    st.subheader("Retrieved Chunks")
    for r, dist in zip(retrieved, dists):
        st.markdown(f"*Page {r['page_no']}* — score {dist:.4f}")
        st.write(r["text"][:800] + ("..." if len(r["text"]) > 800 else ""))
        st.write("---")