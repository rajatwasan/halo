import json

import pytest

from forecaster.env.corpus_file import CorpusFile
from forecaster.tests.conftest import FIXTURES


def test_docs_of_a_question_are_read_back_whole(docs):
    corpus = CorpusFile(FIXTURES / "corpus.jsonl")
    assert corpus.docs("pm-001") == [d for d in docs if d.question_id == "pm-001"]
    assert corpus.docs("pm-003") == [d for d in docs if d.question_id == "pm-003"]


def test_a_question_without_docs_has_an_empty_corpus():
    assert CorpusFile(FIXTURES / "corpus.jsonl").docs("ks-002") == []


def test_non_ascii_text_keeps_its_offsets(tmp_path):
    rows = [
        {"question_id": "a", "doc_id": "1", "url": "https://x/1", "title": "Élection — résultats", "text": "é" * 40},
        {"question_id": "b", "doc_id": "2", "url": "https://x/2", "title": "Second", "text": "plain"},
    ]
    path = tmp_path / "corpus.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps({**row, "published_date": "2026-01-01", "source_query": "q", "provider": "gdelt"}) + "\n\n"
            )
    corpus = CorpusFile(path)
    assert [d.title for d in corpus.docs("b")] == ["Second"]
    assert corpus.docs("a")[0].text == "é" * 40


def test_a_missing_corpus_file_fails_at_construction(tmp_path):
    with pytest.raises(FileNotFoundError):
        CorpusFile(tmp_path / "absent.jsonl")
