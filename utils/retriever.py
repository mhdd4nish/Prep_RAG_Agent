import os
import pickle

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

load_dotenv()

STORE_DIR = os.path.join(os.path.dirname(__file__), "../data/vectorstore")
FAISS_PATH = os.path.join(STORE_DIR, "faiss_index")
BM25_PATH = os.path.join(STORE_DIR, "bm25.pkl")
CHUNKS_PATH = os.path.join(STORE_DIR, "chunks.pkl")

class HybridRetriever:
    """Loads FAISS nad BM25 indexes and combines results"""

    def __init__(self, top_k: int=5, rrf_k: int = 60):
        """rrf_k: RRF smoothing constant (60 is standard)"""

        self.top_k = top_k
        self.rrf_k = rrf_k
        self._faiss = None
        self._bm25 = None
        self._chunks : list[str] = []
        self.load_indexes()
    
    def load_indexes(self):
        if not os.path.exists(FAISS_PATH):
            raise FileNotFoundError(
                f"FAISS index not found at {FAISS_PATH}. \n"
            )
        
        embeddings = HuggingFaceEmbeddings(
            model_name = "all-MiniLM-L6-v2",
        )
        self._faiss = FAISS.load_local(
            FAISS_PATH, embeddings, allow_dangerous_deserialization = True,
        )

        with open(BM25_PATH, "rb") as f:
            self._bm25 = pickle.load(f)

        with open(CHUNKS_PATH, "rb") as f:
            self._chunks = pickle.load(f)

    def faiss_search(self, query:str, n: int) -> list[tuple[int, str]]:
        """Returns (rank, chunk_text) pairs from FAISS"""
        results = self._faiss.similarity_search(query, k=n)
        return [(i, doc.page_content) for i, doc in enumerate(results)]
    
    def bm25_search(self, query: str, n:int) -> list[tuple[int, str]]:
        """Returns (rank, chunk_text) pairs from BM25"""
        tokenised_query = query.lower().split()
        scores = self._bm25.get_scores(tokenised_query)
        top_indices = sorted(range(len(scores)), key = lambda i : scores[i], reverse=True)[:n]
        return [(rank, self._chunks[idx]) for rank, idx in enumerate(top_indices)]

    def reciprocal_rank_fusion(self, faiss_results: list[tuple[int, str]],
                               bm25_results: list[tuple[int, str]]) -> list[str]:
        """Merges two ranked lists using RRF.
        Each unique chunk gets a combined score"""

        scores: dict[str, float] = {}

        for rank, text in faiss_results:
            scores[text] = scores.get(text, 0) + 1/(rank + self.rrf_k)
        
        for rank, text in bm25_results:
            scores[text] = scores.get(text, 0) + 1/(rank + self.rrf_k)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [text for text, _ in ranked[:self.top_k]]

    def get_relevant_documents(self, query: str) -> list[Document]:
        """Returns top_k Document objects. Wrap plain text back into Document"""
        n_candidates = self.top_k * 3
        faiss_results = self.faiss_search(query, n_candidates)
        bm25_results = self.bm25_search(query, n_candidates)
        fused_texts = self.reciprocal_rank_fusion(faiss_results, bm25_results)

        return [Document(page_content = text) for text in fused_texts]
    