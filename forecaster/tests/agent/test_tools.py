from datetime import date

import pytest

from forecaster.agent.prompt import READ_MAX_CHARS, SNIPPET_CHARS
from forecaster.agent.tools import NO_RESULTS, ToolError, read, search
from forecaster.retrieval import CorpusIndex
from forecaster.schema import Doc

CUTOFF = date(2026, 3, 1)


@pytest.fixture
def index(docs) -> CorpusIndex:
    return CorpusIndex([d for d in docs if d.question_id == "pm-001"], cutoff=CUTOFF)


def _doc(text: str) -> Doc:
    return Doc("q", "d", "https://example.com/long", "Long read", date(2026, 1, 1), text, "query", "gdelt")


def test_search_lists_title_url_date_and_snippet_of_pre_cutoff_docs_only(index):
    out = search(index, "fed rate cut march")
    assert "https://example.com/fed-holds-january" in out
    assert "https://example.com/fed-day-before" in out
    assert "Markets price low odds of a March Fed cut" in out
    assert "published: 2026-02-28" in out
    assert "one in five chance" in out
    for leaked in ("fed-on-forecast-date", "fed-decision", "undated-fed-explainer"):
        assert leaked not in out


def test_search_respects_k(index):
    assert search(index, "fed rate cut march", k=1).count("url: ") == 1


def test_search_without_hits_says_so():
    assert search(CorpusIndex([], cutoff=CUTOFF), "anything") == NO_RESULTS


def test_search_snippet_is_capped():
    index = CorpusIndex([_doc("word " * 1000)], cutoff=CUTOFF)
    snippet = search(index, "word").split("snippet: ", 1)[1]
    assert len(snippet) == SNIPPET_CHARS


def test_read_returns_the_document_text(index):
    out = read(index, "https://example.com/fed-holds-january")
    assert "Fed holds rates steady in January" in out
    assert "published: 2026-01-29" in out
    assert "signaling no rush to cut rates" in out


def test_read_truncates_the_text_to_the_read_cap():
    index = CorpusIndex([_doc("z" * (READ_MAX_CHARS + 500))], cutoff=CUTOFF)
    out = read(index, "https://example.com/long")
    assert out.count("z") == READ_MAX_CHARS


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/never-seen",
        "https://example.com/fed-decision",  # in the corpus file, published after the cutoff
        "https://example.com/undated-fed-explainer",
    ],
)
def test_read_of_a_url_outside_the_index_is_a_tool_error(index, url):
    with pytest.raises(ToolError, match="search"):
        read(index, url)
