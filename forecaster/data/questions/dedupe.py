"""Title Jaccard clusters within fourteen days of market close."""

import hashlib
import re
from collections import defaultdict, deque
from dataclasses import replace

from forecaster.schema import Question


def assign_groups(questions: list[Question]) -> list[Question]:
    """Assign deterministic connected-component IDs without changing date or split fields."""
    ordered = sorted(questions, key=lambda q: (q.close_date, q.id))
    parents = list(range(len(ordered)))
    tokens = [set(re.findall(r"[a-z0-9]+", q.title.lower())) for q in ordered]
    postings = defaultdict(deque)

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, question in enumerate(ordered):
        candidates = set()
        for token in tokens[index]:
            posting = postings[token]
            while posting and (question.close_date - ordered[posting[0]].close_date).days > 14:
                posting.popleft()
            candidates.update(posting)
        for previous in candidates:
            union = tokens[index] | tokens[previous]
            if union and len(tokens[index] & tokens[previous]) / len(union) >= 0.6:
                parents[root(index)] = root(previous)
        for token in tokens[index]:
            postings[token].append(index)
    members = defaultdict(list)
    for index, question in enumerate(ordered):
        members[root(index)].append(question.id)
    identifiers = {
        key: "event-" + hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:20]
        for key, ids in members.items()
    }
    groups = {q.id: identifiers[root(i)] for i, q in enumerate(ordered)}
    return [replace(q, dedupe_group=groups[q.id]) for q in questions]
