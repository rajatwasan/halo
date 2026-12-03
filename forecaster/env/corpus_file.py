"""A corpus JSONL addressed by question, read one question at a time."""

import json
from datetime import date
from pathlib import Path

from forecaster.schema import Doc


class CorpusFile:
    """Holds the line offsets of each question's docs, never their text: a rollout actor keeps in memory only the
    questions it is playing, not the whole corpus."""

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._offsets: dict[str, list[int]] = {}
        offset = 0
        with open(self._path, "rb") as f:
            for line in f:
                if line.strip():
                    self._offsets.setdefault(json.loads(line)["question_id"], []).append(offset)
                offset += len(line)

    def docs(self, question_id: str) -> list[Doc]:
        """The docs written for ``question_id`` in file order; empty for a question the file holds none for."""
        docs = []
        with open(self._path, "rb") as f:
            for offset in self._offsets.get(question_id, ()):
                f.seek(offset)
                row = json.loads(f.readline())
                if row["published_date"] is not None:
                    row["published_date"] = date.fromisoformat(row["published_date"])
                docs.append(Doc(**row))
        return docs
