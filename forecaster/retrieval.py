"""Date-guarded BM25 search over one question's cached corpus, the only evidence the agent ever sees."""

import math
import re
from collections import Counter
from datetime import date

from forecaster.schema import Doc

BM25_K1 = 1.5
BM25_B = 0.75
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class CorpusIndex:
    """BM25 index over the docs published strictly before ``cutoff``; undated docs are dropped, never kept."""

    def __init__(self, docs: list[Doc], cutoff: date):
        self.cutoff = cutoff
        self._docs = [d for d in docs if d.published_date is not None and d.published_date < cutoff]
        self._by_url = {d.url: d for d in self._docs}
        self._tf = [Counter(_tokens(f"{d.title} {d.text}")) for d in self._docs]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg_len = sum(self._len) / len(self._len) if self._len else 0.0
        df = Counter(term for tf in self._tf for term in tf)
        n = len(self._docs)
        self._idf = {term: math.log(1 + (n - c + 0.5) / (c + 0.5)) for term, c in df.items()}

    def __len__(self) -> int:
        return len(self._docs)

    def search(self, query: str, k: int = 8) -> list[Doc]:
        """Return up to ``k`` docs by descending BM25 score; docs matching no query term are not returned."""
        terms = set(_tokens(query))
        scored = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            for term in terms & tf.keys():
                norm = BM25_K1 * (1 - BM25_B + BM25_B * self._len[i] / self._avg_len)
                score += self._idf[term] * tf[term] * (BM25_K1 + 1) / (tf[term] + norm)
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [self._docs[i] for _, i in scored[:k]]

    def read(self, url: str) -> Doc | None:
        """Return the kept doc at ``url``, or ``None`` when it is unknown or was dropped by the date guard."""
        return self._by_url.get(url)
