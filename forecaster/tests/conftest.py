"""Shared fixtures for the forecaster tests: the hand-made questions and corpus under fixtures/."""

from pathlib import Path

import pytest

from forecaster.schema import Doc, Question, read_jsonl

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def questions() -> list[Question]:
    return read_jsonl(FIXTURES / "questions.jsonl", Question)


@pytest.fixture
def docs() -> list[Doc]:
    return read_jsonl(FIXTURES / "corpus.jsonl", Doc)
