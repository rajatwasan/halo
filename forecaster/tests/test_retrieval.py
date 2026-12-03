from datetime import date

from forecaster.retrieval import CorpusIndex


def _pm001(docs):
    return [d for d in docs if d.question_id == "pm-001"]


def test_search_never_returns_doc_on_or_after_cutoff(docs):
    idx = CorpusIndex(_pm001(docs), cutoff=date(2026, 3, 1))
    hits = idx.search("fed rate cut march", k=50)
    assert hits
    assert all(d.published_date < date(2026, 3, 1) for d in hits)
    assert len(idx) == 2  # on-cutoff, post-cutoff and undated docs are dropped


def test_search_ranks_relevant_doc_first(docs):
    idx = CorpusIndex(_pm001(docs), cutoff=date(2026, 3, 1))
    assert idx.search("futures odds", k=1)[0].doc_id == "d2"


def test_search_respects_k(docs):
    idx = CorpusIndex(_pm001(docs), cutoff=date(2026, 3, 1))
    assert len(idx.search("fed", k=1)) == 1


def test_search_no_match_returns_empty(docs):
    idx = CorpusIndex(_pm001(docs), cutoff=date(2026, 3, 1))
    assert idx.search("zzzz qqqq") == []


def test_search_empty_index():
    assert CorpusIndex([], cutoff=date(2026, 1, 1)).search("x") == []


def test_read_only_serves_kept_docs(docs):
    idx = CorpusIndex(_pm001(docs), cutoff=date(2026, 3, 1))
    assert idx.read("https://example.com/fed-day-before").doc_id == "d2"
    assert idx.read("https://example.com/fed-decision") is None
    assert idx.read("https://nope.example") is None
