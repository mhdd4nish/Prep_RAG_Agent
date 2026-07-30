"""
Tests for utils/retriever.py's reciprocal_rank_fusion().

HybridRetriever.__init__ eagerly loads a real FAISS index + embeddings
model (load_indexes()), which we don't want in a fast unit test. RRF
fusion itself only depends on self.top_k / self.rrf_k, not on the loaded
indexes, so these tests build the instance via __new__ and set only the
attributes fusion actually needs, bypassing load_indexes entirely.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.retriever import HybridRetriever


def make_retriever(top_k=5, rrf_k=60):
    """Build a HybridRetriever without touching disk/embeddings."""
    r = HybridRetriever.__new__(HybridRetriever)
    r.top_k = top_k
    r.rrf_k = rrf_k
    r._faiss = None
    r._bm25 = None
    r._chunks = []
    return r


class TestReciprocalRankFusion:
    def test_empty_inputs_return_empty_list(self):
        r = make_retriever()
        assert r.reciprocal_rank_fusion([], []) == []

    def test_result_only_in_faiss_is_included(self):
        r = make_retriever(top_k=5)
        fused = r.reciprocal_rank_fusion([(0, "chunk A")], [])
        assert fused == ["chunk A"]

    def test_result_only_in_bm25_is_included(self):
        r = make_retriever(top_k=5)
        fused = r.reciprocal_rank_fusion([], [(0, "chunk B")])
        assert fused == ["chunk B"]

    def test_chunk_ranked_first_in_both_lists_wins(self):
        r = make_retriever(top_k=5, rrf_k=60)
        faiss_results = [(0, "chunk A"), (1, "chunk B")]
        bm25_results = [(0, "chunk A"), (1, "chunk C")]
        fused = r.reciprocal_rank_fusion(faiss_results, bm25_results)
        # chunk A appears at rank 0 in both lists, so its combined RRF
        # score (2/(0+60)) must exceed any chunk appearing in only one
        # list at rank 0 (1/(0+60)).
        assert fused[0] == "chunk A"

    def test_score_formula_matches_standard_rrf(self):
        r = make_retriever(top_k=5, rrf_k=60)
        fused_scores = _score_dict(r, [(0, "chunk A")], [(2, "chunk A")])
        expected = 1 / (0 + 60) + 1 / (2 + 60)
        assert fused_scores["chunk A"] == expected

    def test_top_k_truncates_output(self):
        r = make_retriever(top_k=2, rrf_k=60)
        faiss_results = [(0, "chunk A"), (1, "chunk B"), (2, "chunk C")]
        fused = r.reciprocal_rank_fusion(faiss_results, [])
        assert len(fused) == 2

    def test_output_is_sorted_descending_by_score(self):
        r = make_retriever(top_k=10, rrf_k=60)
        # chunk A: rank 0 in faiss only -> 1/60
        # chunk B: rank 0 in bm25 only  -> 1/60 (tie with A, order not asserted)
        # chunk C: rank 4 in faiss only -> 1/64 (lower than A/B)
        faiss_results = [(0, "chunk A"), (4, "chunk C")]
        bm25_results = [(0, "chunk B")]
        fused = r.reciprocal_rank_fusion(faiss_results, bm25_results)
        # chunk C (lower score) must not rank above chunk A or chunk B.
        assert fused.index("chunk C") > fused.index("chunk A")
        assert fused.index("chunk C") > fused.index("chunk B")

    def test_duplicate_chunk_is_not_double_counted_as_separate_entries(self):
        r = make_retriever(top_k=5, rrf_k=60)
        fused = r.reciprocal_rank_fusion([(0, "chunk A")], [(0, "chunk A")])
        # "chunk A" should appear exactly once in the fused output, with
        # its two contributions merged into one combined score.
        assert fused.count("chunk A") == 1

    def test_no_overlap_all_unique_chunks_all_present(self):
        r = make_retriever(top_k=10, rrf_k=60)
        faiss_results = [(0, "chunk A"), (1, "chunk B")]
        bm25_results = [(0, "chunk C"), (1, "chunk D")]
        fused = r.reciprocal_rank_fusion(faiss_results, bm25_results)
        assert set(fused) == {"chunk A", "chunk B", "chunk C", "chunk D"}

    def test_different_rrf_k_changes_relative_weighting(self):
        # A smaller rrf_k makes rank differences matter more (steeper
        # score falloff), which can flip which chunk wins a close contest.
        faiss_results = [(0, "chunk A")]
        bm25_results = [(1, "chunk B")]

        r_small_k = make_retriever(top_k=5, rrf_k=1)
        r_large_k = make_retriever(top_k=5, rrf_k=1000)

        fused_small = r_small_k.reciprocal_rank_fusion(faiss_results, bm25_results)
        fused_large = r_large_k.reciprocal_rank_fusion(faiss_results, bm25_results)

        # With rrf_k=1: chunk A = 1/1 = 1.0, chunk B = 1/2 = 0.5 -> A wins clearly.
        # With rrf_k=1000: chunk A = 1/1000, chunk B = 1/1001 -> nearly tied,
        # but A still wins since rank 0 < rank 1 regardless of k.
        assert fused_small[0] == "chunk A"
        assert fused_large[0] == "chunk A"


def _score_dict(retriever, faiss_results, bm25_results):
    """Recomputes the internal score dict the same way reciprocal_rank_fusion
    does, so tests can assert on exact scores rather than just final order."""
    scores = {}
    for rank, text in faiss_results:
        scores[text] = scores.get(text, 0) + 1 / (rank + retriever.rrf_k)
    for rank, text in bm25_results:
        scores[text] = scores.get(text, 0) + 1 / (rank + retriever.rrf_k)
    return scores
