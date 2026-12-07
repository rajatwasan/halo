"""Public Metaculus binary posts and community prediction histories."""

import logging
from datetime import UTC, date, datetime
from urllib.error import HTTPError

from forecaster.data.questions.records import build_question, parse_datetime
from forecaster.data.questions.transport import get_json
from forecaster.schema import Question

logger = logging.getLogger(__name__)

API = "https://www.metaculus.com/api/posts/"
PAGE_SIZE = 100


def _outcome(question: dict) -> int | None:
    resolution = question.get("resolution")
    if resolution in ("yes", "YES"):
        return 1
    if resolution in ("no", "NO"):
        return 0
    return None


def _is_binary(post: dict, resolved: bool) -> bool:
    question = post.get("question")
    return (
        isinstance(question, dict)
        and question.get("type") == "binary"
        and (_outcome(question) is not None if resolved else question.get("resolution") in (None, ""))
    )


def _question(post: dict, resolved: bool) -> Question | None:
    question = post["question"]
    aggregations = question.get("aggregations") or {}
    method = question.get("default_aggregation_method", "recency_weighted")
    aggregation = aggregations.get(method) or {}
    history = []
    for point in aggregation.get("history") or []:
        timestamp = parse_datetime(point.get("start_time"))
        centers = point.get("centers")
        if timestamp is not None and isinstance(centers, list) and len(centers) == 1:
            history.append((timestamp, centers[0]))
    closed = parse_datetime(question.get("actual_close_time") or question.get("scheduled_close_time"))
    resolution = parse_datetime(
        question.get("actual_resolve_time") if resolved else question.get("scheduled_resolve_time")
    )
    if closed is None or resolution is None:
        return None
    if not resolved:
        opened = parse_datetime(question.get("open_time"))
        if opened is None or not opened <= datetime.now(UTC) < closed or question.get("actual_resolve_time"):
            return None
    categories = post.get("projects", {}).get("category") or []
    category = categories[0].get("slug", "other") if categories and isinstance(categories[0], dict) else "other"
    criteria = "\n\n".join(
        value
        for field in ("description", "resolution_criteria", "fine_print")
        if isinstance(value := question.get(field), str)
    )
    return build_question(
        source="metaculus",
        market_id=post["id"],
        title=post.get("title"),
        criteria=criteria,
        opened=question.get("open_time"),
        closed=min(closed, resolution),
        resolved=resolution,
        outcome=_outcome(question) if resolved else None,
        history=history,
        volume=post.get("nr_forecasters", question.get("nr_forecasters")),
        category=category,
        url=f"https://www.metaculus.com/questions/{post['id']}/",
        scheduled=closed,
    )


def _fetch(resolved: bool, since: date | None, until: date) -> list[Question]:
    rows = []
    offset = 0
    seen = set()
    pages = set()
    while True:
        page = get_json(
            API,
            {
                "statuses": "resolved" if resolved else "open",
                "forecast_type": "binary",
                "limit": PAGE_SIZE,
                "offset": offset,
                "include_cp_history": "true",
                "include_descriptions": "true",
                "with_cp": "true",
                "order_by": "-published_at",
            },
        )
        if not isinstance(page, dict) or not isinstance(page.get("results"), list):
            raise ValueError("Metaculus posts response must contain a results list")
        signature = tuple(str(post.get("id")) for post in page["results"])
        if signature in pages:
            raise ValueError("Metaculus posts pagination did not advance")
        pages.add(signature)
        posts = [post for post in page["results"] if isinstance(post.get("question"), dict)]
        if resolved and offset == 0 and posts and all(post["question"].get("resolution") is None for post in posts):
            # Anonymous requests get resolved posts with the resolution and forecast history withheld.
            logger.warning("Skipping Metaculus: resolutions are withheld without an API token")
            return []
        for post in page["results"]:
            identifier = post.get("id")
            if identifier in seen or not _is_binary(post, resolved):
                continue
            seen.add(identifier)
            question = post["question"]
            timestamp = parse_datetime(
                question.get("actual_resolve_time") if resolved else question.get("scheduled_resolve_time")
            )
            if timestamp is None or timestamp.date() > until or (since and timestamp.date() < since):
                continue
            if not question.get("aggregations"):
                try:
                    post = get_json(f"{API}{identifier}/", {"include_cp_history": "true"})
                except HTTPError as error:
                    if error.code in (400, 404, 410):
                        logger.warning("Dropping Metaculus post %s: detail HTTP %s", identifier, error.code)
                        continue
                    raise
                if not isinstance(post, dict) or not _is_binary(post, resolved):
                    continue
            row = _question(post, resolved)
            if row is not None:
                rows.append(row)
        if not page.get("next"):
            return rows
        offset += PAGE_SIZE


def _fetch_public(resolved: bool, since: date | None, until: date) -> list[Question]:
    try:
        return _fetch(resolved, since, until)
    except HTTPError as error:
        if error.code not in (401, 403):
            raise
        logger.warning("Skipping Metaculus: public API requires authentication (HTTP %s)", error.code)
        return []


def fetch_resolved(since: date, until: date) -> list[Question]:
    """Fetch clean binary resolutions; log and skip unavailable authenticated data."""
    return _fetch_public(True, since, until)


def fetch_open(resolving_before: date) -> list[Question]:
    """Fetch open binary posts scheduled to resolve by the inclusive UTC date."""
    return _fetch_public(False, datetime.now(UTC).date(), resolving_before)
