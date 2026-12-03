"""What the agent's two tools return: search hits and document text from one question's date-guarded index."""

from forecaster.agent.prompt import READ_MAX_CHARS, SEARCH_K, SNIPPET_CHARS
from forecaster.retrieval import CorpusIndex
from forecaster.schema import Doc

NO_RESULTS = "No results."


class ToolError(ValueError):
    """A call the tool refuses; the model reads it as ``Error: <message>`` and the episode goes on."""


def _header(doc: Doc) -> str:
    return f"{doc.title}\nurl: {doc.url}\npublished: {doc.published_date.isoformat()}"


def search(index: CorpusIndex, query: str, k: int = SEARCH_K) -> str:
    """The top ``k`` hits as numbered title, url, date and snippet blocks, or :data:`NO_RESULTS`."""
    docs = index.search(query, k)
    if not docs:
        return NO_RESULTS
    return "\n\n".join(
        f"[{rank}] {_header(doc)}\nsnippet: {' '.join(doc.text.split())[:SNIPPET_CHARS]}"
        for rank, doc in enumerate(docs, 1)
    )


def read(index: CorpusIndex, url: str) -> str:
    """The document at ``url``, its text cut to ``READ_MAX_CHARS``. Raises :class:`ToolError` for a url the index
    does not hold, worded alike whether the url is invented or its document was dropped by the date guard."""
    doc = index.read(url)
    if doc is None:
        raise ToolError(f"no document at {url!r}; read takes a url returned by search")
    return f"{_header(doc)}\n\n{doc.text[:READ_MAX_CHARS]}"
