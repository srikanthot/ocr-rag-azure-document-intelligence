from app.clients.search_client import normalised_relevance


def test_reranker_score_is_scaled_to_unit_range():
    assert normalised_relevance(0.03, 2.0) == 0.5
    assert normalised_relevance(0.03, 4.2) == 1.0


def test_rrf_score_is_normalised_when_no_reranker():
    # a document ranked first by both BM25 and vector search scores about 2/61
    assert normalised_relevance(2 / 61, None) > 0.95
    assert normalised_relevance(1 / 80, None) < 0.4
