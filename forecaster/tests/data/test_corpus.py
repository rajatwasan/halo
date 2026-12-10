"""Integration checks for date guards, audits, budgets, and partial corpus output."""

import json
from dataclasses import replace
from datetime import timedelta
from unittest.mock import MagicMock

import pytest
import requests

from forecaster.data.corpus import build
from forecaster.schema import Doc, read_jsonl, write_jsonl


def article(question, *, published=True, offset=-1, doc_id="article"):
    return Doc(
        question_id=question.id,
        doc_id=doc_id,
        url=f"https://news.example/{doc_id}",
        title="Background news",
        published_date=question.forecast_date + timedelta(days=offset) if published else None,
        text="Background evidence before the event.",
        source_query="background",
        provider="firecrawl",
    )


@pytest.fixture
def pipeline(monkeypatch, tmp_path, questions):
    question = next(q for q in questions if q.split == "test")
    input_path = tmp_path / "questions.jsonl"
    out_path = tmp_path / "corpus.jsonl"
    write_jsonl(input_path, [question])
    provider = MagicMock(credits_used=0, budget_exhausted=False)
    client = MagicMock()
    client.generate_queries.return_value = ["background"]
    auditor = MagicMock(checked=0, dropped=0, examples=[])
    auditor.filter.side_effect = lambda q, docs: docs
    monkeypatch.setattr(build.FirecrawlProvider, "from_env", lambda: provider)
    monkeypatch.setattr(build.QueryClient, "from_env", lambda: client)
    monkeypatch.setattr(build, "Auditor", lambda **kwargs: auditor)
    return question, input_path, out_path, provider, auditor


def test_undated_doc_dropped(pipeline):
    question, source, output, provider, auditor = pipeline
    provider.fetch.return_value = iter([article(question, published=False)])
    build.main(str(source), str(output), "firecrawl")
    assert read_jsonl(output, Doc) == []
    auditor.filter.assert_called_once_with(question, [])


@pytest.mark.parametrize("offset", [0, 1])
def test_doc_on_forecast_date_dropped(pipeline, offset):
    question, source, output, provider, _ = pipeline
    provider.fetch.return_value = iter([article(question, offset=offset)])
    build.main(str(source), str(output), "firecrawl")
    assert read_jsonl(output, Doc) == []


def test_doc_naming_a_later_date_dropped(pipeline):
    question, source, output, provider, auditor = pipeline
    day_after = (question.forecast_date + timedelta(days=1)).strftime("%B %d, %Y")
    later = replace(article(question, doc_id="later"), text=f"The result came on {day_after}.")
    provider.fetch.return_value = iter([later, article(question)])
    build.main(str(source), str(output), "firecrawl")
    assert read_jsonl(output, Doc) == [article(question)]
    auditor.filter.assert_called_once_with(question, [article(question)])


def test_audit_drops_outcome_mentions(pipeline):
    question, source, output, provider, auditor = pipeline
    provider.fetch.return_value = iter([article(question)])
    auditor.filter.side_effect = None
    auditor.filter.return_value = []
    build.main(str(source), str(output), "firecrawl")
    assert read_jsonl(output, Doc) == []
    assert auditor.filter.call_args.args[1] == [article(question)]


def test_firecrawl_credit_budget_stops(pipeline):
    question, source, output, provider, _ = pipeline

    def fetch(*args, **kwargs):
        yield article(question)
        provider.credits_used = 2
        provider.budget_exhausted = True
        raise build.CreditBudgetExceeded("Firecrawl credit cap reached")

    provider.fetch.side_effect = fetch
    build.main(str(source), str(output), "firecrawl")
    assert read_jsonl(output, Doc) == [article(question)]
    stats = json.loads(output.with_suffix(".stats.json").read_text())
    assert stats["credits_used"] == 2
    assert stats["status"] == "budget_exhausted"
    assert stats["n_completed"] == 0


def test_stats_count_unprocessed_questions_as_empty(pipeline):
    question, source, output, provider, _ = pipeline
    write_jsonl(source, [question, replace(question, id="other")])
    provider.fetch.return_value = iter([article(question)])
    provider.budget_exhausted = True
    build.main(str(source), str(output), "firecrawl")
    stats = json.loads(output.with_suffix(".stats.json").read_text())
    assert stats["n_questions"] == 2
    assert stats["n_docs"] == 1
    assert stats["empty_corpus_pct"] == 50.0
    assert stats["splits"]["test"]["n_empty"] == 1


def test_wrong_question_duplicate_and_empty_text_dropped(pipeline):
    question, source, output, provider, _ = pipeline
    doc = article(question)
    provider.fetch.return_value = iter([doc, doc, replace(doc, question_id="wrong"), replace(doc, text=" ")])
    build.main(str(source), str(output), "firecrawl")
    assert read_jsonl(output, Doc) == [doc]


def test_audit_failure_writes_checkpoint_then_raises(pipeline):
    question, source, output, provider, auditor = pipeline
    provider.fetch.return_value = iter([article(question)])
    auditor.filter.side_effect = RuntimeError("audit unavailable")
    with pytest.raises(RuntimeError, match="audit unavailable"):
        build.main(str(source), str(output), "firecrawl")
    assert read_jsonl(output, Doc) == []
    stats = json.loads(output.with_suffix(".stats.json").read_text())
    assert stats["status"] == "error"
    assert stats["errors"] == [{"question_id": question.id, "error_type": "RuntimeError"}]


@pytest.mark.parametrize("provider,max_docs,queries", [("other", 30, 4), ("firecrawl", 0, 4), ("gdelt", 30, 0)])
def test_invalid_settings_do_not_initialize_clients(pipeline, monkeypatch, provider, max_docs, queries):
    _, source, output, _, _ = pipeline
    factory = MagicMock()
    monkeypatch.setattr(build.QueryClient, "from_env", factory)
    with pytest.raises(ValueError):
        build.main(str(source), str(output), provider, max_docs, queries)
    factory.assert_not_called()


def test_existing_output_not_overwritten(pipeline):
    _, source, output, _, _ = pipeline
    output.write_text("existing evidence\n")
    with pytest.raises(FileExistsError):
        build.main(str(source), str(output), "firecrawl")
    assert output.read_text() == "existing evidence\n"


def test_full_pipeline_with_mocked_http(monkeypatch, tmp_path, questions):
    question = next(q for q in questions if q.split == "test")
    source, output = tmp_path / "questions.jsonl", tmp_path / "corpus.jsonl"
    write_jsonl(source, [question])
    monkeypatch.setenv("NEBIUS_BASE_URL", "https://query.example/v1")
    monkeypatch.setenv("NEBIUS_API_KEY", "synthetic-query-key")
    monkeypatch.setenv("QUERY_MODEL", "synthetic-model")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "synthetic-search-key")
    monkeypatch.setenv("FIRECRAWL_CREDIT_CAP", "7")

    def post(session, url, **kwargs):
        payload_in = kwargs["json"]
        if url.endswith("chat/completions"):
            if "Generate diverse" in payload_in["messages"][0]["content"]:
                content = '["background"]'
            else:
                documents = json.loads(payload_in["messages"][1]["content"])["documents"]
                content = json.dumps(
                    [
                        {"doc_id": doc["doc_id"], "reveals_outcome": doc["title"] == "Leaked", "reason": doc["title"]}
                        for doc in documents
                    ]
                )
            payload = {"choices": [{"message": {"content": content}}]}
        elif url.endswith("search"):
            payload = {"success": True, "data": {"web": [{"url": f"https://news.example/{i}"} for i in range(5)]}}
        else:
            index = int(payload_in["url"].rsplit("/", 1)[1])
            payload = {
                "success": True,
                "data": {
                    "markdown": "Evidence about the event.",
                    "metadata": {
                        "datePublished": (question.forecast_date - timedelta(days=1)).isoformat(),
                        "title": "Leaked" if index == 4 else "Safe",
                    },
                },
            }
        return MagicMock(status_code=200, json=lambda: payload)

    monkeypatch.setattr(requests.Session, "post", post)
    build.main(str(source), str(output), "firecrawl", queries_per_q=1)
    docs = read_jsonl(output, Doc)
    assert len(docs) == 4
    assert all(doc.published_date < question.forecast_date for doc in docs)
    stats = json.loads(output.with_suffix(".stats.json").read_text())
    assert stats["credits_used"] == 7
    assert stats["audited_docs"] == 5
    assert stats["audit_dropped"] == 1
    assert len(stats["audited_examples"]) == 5
    assert stats["empty_corpus_pct"] == 0
    assert stats["n_completed"] == 1
    assert stats["status"] == "complete"


def _audit_failing_for(question_id):
    def audit(question, docs):
        if question.id == question_id:
            raise RuntimeError("audit down")
        return docs

    return audit


def test_failed_question_is_skipped_within_the_error_allowance(pipeline):
    question, source, output, provider, auditor = pipeline
    write_jsonl(source, [question, replace(question, id="other")])
    provider.fetch.side_effect = lambda q, queries, max_docs: iter([article(q)])
    auditor.filter.side_effect = _audit_failing_for(question.id)
    build.main(str(source), str(output), "firecrawl", max_errors=1)
    assert [doc.question_id for doc in read_jsonl(output, Doc)] == ["other"]
    stats = json.loads(output.with_suffix(".stats.json").read_text())
    assert stats["completed_ids"] == ["other"]
    assert stats["errors"] == [{"question_id": question.id, "error_type": "RuntimeError"}]


def test_resume_keeps_finished_questions_and_retries_the_rest(pipeline):
    question, source, output, provider, auditor = pipeline
    write_jsonl(source, [question, replace(question, id="other")])
    provider.fetch.side_effect = lambda q, queries, max_docs: iter([article(q)])
    auditor.filter.side_effect = _audit_failing_for("other")
    build.main(str(source), str(output), "firecrawl", max_errors=1)
    auditor.filter.side_effect = lambda q, docs: docs
    provider.fetch.reset_mock()
    build.main(str(source), str(output), "firecrawl", resume=True)
    assert [call.args[0].id for call in provider.fetch.call_args_list] == ["other"]
    assert sorted(doc.question_id for doc in read_jsonl(output, Doc)) == sorted([question.id, "other"])


def test_long_document_is_capped_before_the_audit(pipeline):
    question, source, output, provider, auditor = pipeline
    provider.fetch.return_value = iter([replace(article(question), text="x" * (build.MAX_DOC_CHARS + 5))])
    build.main(str(source), str(output), "firecrawl")
    assert len(auditor.filter.call_args.args[1][0].text) == build.MAX_DOC_CHARS


@pytest.mark.parametrize(
    "url", ["https://polymarket.com/event/x", "https://www.metaculus.com/questions/1/", "https://kalshi.com/markets/x"]
)
def test_prediction_market_pages_never_enter_the_corpus(pipeline, url):
    question, source, output, provider, _ = pipeline
    provider.fetch.return_value = iter([replace(article(question), url=url)])
    build.main(str(source), str(output), "firecrawl")
    assert read_jsonl(output, Doc) == []
