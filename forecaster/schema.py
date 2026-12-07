"""Records shared by every forecaster stage (questions, corpus docs, trajectories) and their JSONL form."""

import dataclasses
import json
import types
import typing
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Question:
    id: str
    source: str
    title: str
    criteria: str
    open_date: date
    close_date: date
    resolve_date: date
    forecast_date: date
    outcome: int | None
    market_prob: float | None
    volume: float | None
    category: str
    dedupe_group: str
    split: str
    play_money: bool
    url: str
    # The platform's planned end; ``close_date`` is earlier when the market resolved early.
    scheduled_close_date: date | None = None


@dataclass(frozen=True)
class Doc:
    question_id: str
    doc_id: str
    url: str
    title: str
    published_date: date | None
    text: str
    source_query: str
    provider: str


@dataclass
class Trajectory:
    question_id: str
    model: str
    seed: int
    messages: list[dict]
    probability: float | None
    outcome: int | None
    brier: float | None
    n_tool_calls: int
    finish: str


def _is_date_field(annotation: Any) -> bool:
    if annotation is date:
        return True
    return isinstance(annotation, types.UnionType) and date in typing.get_args(annotation)


def _date_fields(cls: type) -> frozenset[str]:
    hints = typing.get_type_hints(cls)
    return frozenset(f.name for f in dataclasses.fields(cls) if _is_date_field(hints[f.name]))


def _to_json(item: Any) -> dict:
    row = dataclasses.asdict(item)
    for name in _date_fields(type(item)):
        if row[name] is not None:
            row[name] = row[name].isoformat()
    return row


def _from_json[T](cls: type[T], row: dict) -> T:
    for name in _date_fields(cls):
        if row.get(name) is not None:
            row[name] = date.fromisoformat(row[name])
    return cls(**row)


def read_jsonl[T](path: str | Path, cls: type[T]) -> list[T]:
    """Read one ``cls`` record per non-empty line; ISO date strings become ``date``."""
    with open(path, encoding="utf-8") as f:
        return [_from_json(cls, json.loads(line)) for line in f if line.strip()]


def write_jsonl(path: str | Path, items: list) -> None:
    """Write dataclass records one per line, dates as ISO strings."""
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(_to_json(item), ensure_ascii=False) + "\n")
