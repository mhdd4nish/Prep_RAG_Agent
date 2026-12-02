import os
import pickle
import sys

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rich.console import Console
from rich.progress import track
from rank_bm25 import BM25Okapi

load_dotenv()

console = Console()

RAW_DIR = os.path.join(os.path.dirname(__file__), "../data/raw")
STORE_DIR = os.path.join(os.path.dirname(__file__), "../data/vectorstore")
FAISS_PATH = os.path.join(STORE_DIR, "faiss_index")
BM25_PATH = os.path.join(STORE_DIR, "bm25.pkl")
CHUNKS_PATH = os.path.join(STORE_DIR, "chunks.pkl")

def load_documents() -> list:
    """Loads all supported files from data/raw"""

    docs=[]
    files = [
        f for f in os.listdir(RAW_DIR) if f.lower().endswith((".pdf", ".txt", ".md"))
    ]

    if not files:
        console.print(
            "No Files Found\n"
            "Add relevant files and rerun"
        )
        sys.exit(0)
    
    console.print(f"Found {len(files)} files in data/raw\n")

    for name in track(files, description="Loading docs"):
        path = os.path.join(RAW_DIR, name)
        try:
            if name.lower().endswith(".pdf"):
                loader = PyPDFLoader(path)
            elif name.lower().endswith((".txt", ".md")):
                loader = TextLoader(path, encoding="utf-8")
            else:
                console.print(f"Skipping unsupported file: {name}")
                continue
            loaded = loader.load()
            for doc in loaded:
                doc.metadata["source_file"] = name
            docs.extend(loaded)
        except Exception as e:
            console.print(f"Error loading doc {name}: {e}")

    console.print(f"Loaded {len(docs)} document pages\n")
    return docs

def split_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 600,
        chunk_overlap = 80,
        length_function = len,
        separators = ["\n\n", "\n", ". ", " ", ""]
    ) 
    chunks = splitter.split_documents(docs)
    console.print(f"Split docs into {len(chunks)} chunks\n")
    return chunks

def build_faiss(chunks: list) -> None:
    """Embed Chunks and saves FAISS index"""
    console.print("Building FAISS index")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    os.makedirs(STORE_DIR, exist_ok=True)
    vectorstore.save_local(FAISS_PATH)
    console.print(f"FAISS index saved to {FAISS_PATH}")

def build_bm25(chunks: list) -> None:
    """Builds BM25 keyword index"""

    console.print("Building BM25 keyword index")
    texts = [chunk.page_content for chunk in chunks]
    tokenised = [text.lower().split() for text in texts]

    bm25 = BM25Okapi(tokenised)

    os.makedirs(STORE_DIR, exist_ok=True)
    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm25, f)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(texts, f)
    
    console.print(f"BM25 index saved to {BM25_PATH}")

def main():
    console.print("Building knowledge base from data/raw \n")
    docs = load_documents()
    chunks = split_documents(docs)
    build_faiss(chunks)
    build_bm25(chunks)
    console.print(
        "\nKnowledge Base is ready\n"
    )

if __name__ == "__main__":
    main()