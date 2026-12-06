"""Leakage audit and date-bounded query generation contracts."""

import json
from dataclasses import replace
from datetime import date
from unittest.mock import Mock

import pytest
import requests

from forecaster.data.corpus.audit import AuditError, Auditor, QueryClient, QueryError
from forecaster.schema import Doc, Question


@pytest.fixture
def question():
    return Question(
        "q-audit",
        "fixture",
        "Will candidate win?",
        "Certified election result",
        date(2026, 1, 1),
        date(2026, 11, 1),
        date(2026, 11, 2),
        date(2026, 3, 1),
        1,
        0.7431,
        100,
        "politics",
        "election",
        "test",
        False,
        "https://market.example/q",
    )


def doc(doc_id="safe", text="Polling remains close."):
    return Doc(
        "q-audit",
        doc_id,
        f"https://news.example/{doc_id}",
        "Election news",
        date(2026, 2, 28),
        text,
        "polling",
        "gdelt",
    )


def verdicts(*items):
    return json.dumps([{"doc_id": key, "reveals_outcome": flag, "reason": reason} for key, flag, reason in items])


def test_audit_drops_outcome_mentions(question):
    client = Mock()
    client.complete.return_value = verdicts(("safe", False, "pre-cutoff polling"), ("leak", True, "reveals outcome"))
    auditor = Auditor(client)
    kept = auditor.filter(question, [doc(), doc("leak", "Candidate won the election.")])
    assert [item.doc_id for item in kept] == ["safe"]
    assert auditor.checked == 2
    assert auditor.dropped == 1
    assert auditor.examples[1]["verdict"] == "drop"
    assert auditor.examples[1]["forecast_date"] == "2026-03-01"


@pytest.mark.parametrize(
    "response", ["yes", "[]", "{}", '[{"doc_id":"safe","reveals_outcome":"false","reason":"safe"}]']
)
def test_audit_malformed_or_missing_verdict_fails_closed(question, response):
    client = Mock()
    client.complete.return_value = response
    auditor = Auditor(client)
    assert auditor.filter(question, [doc()]) == []
    assert auditor.dropped == 1


def test_audit_duplicate_verdict_fails_closed(question):
    client = Mock()
    client.complete.return_value = verdicts(("safe", False, "safe"), ("safe", True, "unsafe"))
    assert Auditor(client).filter(question, [doc()]) == []


def test_audit_prompt_has_full_text_but_no_market_or_outcome(question):
    client = Mock()
    client.complete.return_value = verdicts(("safe", False, "safe"))
    long_text = "a" * 25000 + "unique trailing evidence"
    Auditor(client).filter(question, [doc(text=long_text)])
    messages = client.complete.call_args.args[0]
    assert long_text in messages[-1]["content"]
    payload = json.loads(messages[-1]["content"])
    assert "outcome" not in payload["question"]
    assert "market_prob" not in payload["question"]
    assert "0.7431" not in messages[-1]["content"]


def test_train_sampling_is_deterministic_and_near_ten_percent(question):
    question = replace(question, split="train")
    docs = [doc(str(i)) for i in range(1000)]
    checked = []

    def complete(messages):
        batch = json.loads(messages[-1]["content"])["documents"]
        checked.extend(item["doc_id"] for item in batch)
        return verdicts(*[(item["doc_id"], False, "safe") for item in batch])

    first = Auditor(Mock(complete=complete))
    assert first.filter(question, docs) == docs
    first_selected = checked.copy()
    checked.clear()
    second = Auditor(Mock(complete=complete))
    assert second.filter(question, list(reversed(docs))) == list(reversed(docs))
    assert set(checked) == set(first_selected)
    assert 70 <= first.checked <= 130
    assert len(first.examples) == 5


def test_audit_batches_and_checks_val_and_fresh(question):
    for split in ("val", "fresh"):
        client = Mock()
        client.complete.side_effect = [verdicts((str(i), False, "safe")) for i in range(6)]
        auditor = Auditor(client, batch_size=1)
        assert len(auditor.filter(replace(question, split=split), [doc(str(i)) for i in range(6)])) == 6
        assert auditor.checked == 6
        assert client.complete.call_count == 6
        assert len(auditor.examples) == 5


def test_generate_queries_hides_ground_truth_and_validates_count(question):
    client = QueryClient("https://llm.example/v1", "secret", "cheap")
    client.complete = Mock(return_value='["election polling", "candidate campaign"]')
    assert client.generate_queries(question, 2) == ["election polling", "candidate campaign"]
    payload = json.loads(client.complete.call_args.args[0][-1]["content"])
    assert payload["question"]["forecast_date"] == "2026-03-01"
    assert "outcome" not in payload["question"]
    assert "market_prob" not in payload["question"]
    client.complete.return_value = '["duplicate", "DUPLICATE"]'
    with pytest.raises(QueryError):
        client.generate_queries(question, 2)


def test_query_client_request_and_safe_error():
    response = Mock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": "[]"}}]}
    session = Mock()
    session.post.return_value = response
    client = QueryClient("https://llm.example/v1/", "private-value", "cheap", session=session)
    assert client.complete([{"role": "user", "content": "query"}]) == "[]"
    assert session.post.call_args.args[0] == "https://llm.example/v1/chat/completions"
    assert session.post.call_args.kwargs["headers"]["Authorization"] == "Bearer private-value"
    session.post.side_effect = requests.RequestException("sensitive private-value")
    with pytest.raises(QueryError) as error:
        client.complete([])
    assert "private-value" not in str(error.value)


def test_query_client_from_env_requires_explicit_settings(monkeypatch):
    for name in ("NEBIUS_BASE_URL", "NEBIUS_API_KEY", "QUERY_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(QueryError, match="NEBIUS_BASE_URL"):
        QueryClient.from_env()


def test_audit_splits_batches_by_serialized_messages_without_truncating(question):
    client = Mock()
    observed = []

    def complete(messages):
        assert len(json.dumps(messages)) <= 3500
        documents = json.loads(messages[-1]["content"])["documents"]
        observed.extend(documents)
        return verdicts(*[(item["doc_id"], False, "safe") for item in documents])

    client.complete.side_effect = complete
    documents = [doc(str(index), text='quoted "evidence" ' * 60) for index in range(5)]
    kept = Auditor(client, max_batch_chars=3500).filter(question, documents)
    assert kept == documents
    assert client.complete.call_count > 1
    assert [(item["doc_id"], item["text"]) for item in observed] == [(item.doc_id, item.text) for item in documents]


def test_audit_oversized_document_rejected_before_any_endpoint_call(question):
    client = Mock()
    documents = [doc("small"), doc("oversized", text="z" * 4000)]
    with pytest.raises(AuditError, match="max_batch_chars"):
        Auditor(client, batch_size=1, max_batch_chars=3500).filter(question, documents)
    client.complete.assert_not_called()


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_audit_batch_character_budget_must_be_positive_integer(limit):
    with pytest.raises(ValueError, match="max_batch_chars"):
        Auditor(Mock(), max_batch_chars=limit)


@pytest.mark.parametrize("fence", ["```json\n{}\n```", "```\n{}\n```", "  ```JSON\n{}\n```  "])
def test_audit_accepts_a_fenced_json_reply(question, fence):
    client = Mock()
    client.complete.return_value = fence.replace("{}", verdicts(("safe", False, "pre-cutoff polling")))
    assert [d.doc_id for d in Auditor(client).filter(question, [doc()])] == ["safe"]


def test_audit_still_rejects_prose_around_json(question):
    client = Mock()
    client.complete.return_value = "Here you go:\n" + verdicts(("safe", False, "pre-cutoff polling"))
    assert Auditor(client).filter(question, [doc()]) == []


def test_audit_miscounted_batch_is_retried_one_document_at_a_time(question):
    client = Mock()
    client.complete.side_effect = [
        verdicts(("safe", False, "pre-cutoff polling")),
        verdicts(("safe", False, "pre-cutoff polling")),
        verdicts(("leak", True, "reports the result")),
    ]
    kept = Auditor(client).filter(question, [doc(), doc("leak", "Candidate won the election.")])
    assert [item.doc_id for item in kept] == ["safe"]
    assert client.complete.call_count == 3


def test_generate_queries_accepts_a_fenced_json_reply(question):
    client = QueryClient("https://llm.example/v1", "secret", "cheap")
    client.complete = Mock(return_value='```json\n["election polling", "candidate campaign"]\n```')
    assert client.generate_queries(question, 2) == ["election polling", "candidate campaign"]
