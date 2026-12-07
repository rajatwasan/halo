"""Public Manifold binary markets and historical bet probabilities."""

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time
from urllib.error import HTTPError, URLError

from forecaster.data.questions.records import build_question, parse_datetime, sample_forecast_date
from forecaster.data.questions.transport import get_json
from forecaster.schema import Question

logger = logging.getLogger(__name__)

API = "https://api.manifold.markets/v0"
PAGE_SIZE = 1000
DETAIL_WORKERS = 4


def _is_binary(market: dict, resolved: bool) -> bool:
    return (
        market.get("outcomeType") == "BINARY"
        and market.get("token", "MANA") == "MANA"
        and market.get("isResolved") is resolved
        and (not resolved or market.get("resolution") in ("YES", "NO"))
    )


def _history(market: dict, cutoff: date) -> list[tuple[datetime, float]]:
    boundary = datetime.combine(cutoff, time.min, UTC)
    params = {
        "contractId": market["id"],
        "limit": PAGE_SIZE,
        "order": "desc",
        "beforeTime": int(boundary.timestamp() * 1000),
    }
    history = []
    cursors = set()
    while True:
        page = get_json(f"{API}/bets", params)
        if not isinstance(page, list):
            raise ValueError("Manifold bets response must be a list")
        for bet in page:
            timestamp = parse_datetime(bet.get("createdTime"))
            if timestamp is not None and timestamp < boundary:
                history.append((timestamp, bet.get("probAfter")))
        if history or len(page) < PAGE_SIZE:
            return history
        cursor = page[-1].get("id")
        if not cursor or cursor in cursors:
            raise ValueError("Manifold bets pagination did not advance")
        cursors.add(cursor)
        params["before"] = cursor


def _question(market: dict, resolved: bool) -> Question | None:
    opened = parse_datetime(market.get("createdTime"))
    closed = parse_datetime(market.get("closeTime"))
    resolution = parse_datetime(market.get("resolutionTime")) if resolved else closed
    if opened is None or closed is None or resolution is None:
        return None
    scheduled, closed = closed, min(closed, resolution)
    if not resolved and not opened <= datetime.now(UTC) < closed:
        return None
    try:
        cutoff = sample_forecast_date(opened.date(), closed.date(), f"manifold:{market['id']}")
    except (KeyError, ValueError):
        return None
    try:
        detail = get_json(f"{API}/market/{market['id']}")
        if not isinstance(detail, dict):
            raise ValueError("Manifold market detail must be an object")
        if not _is_binary(detail, resolved):
            return None
        history = _history(detail, cutoff)
    except HTTPError as error:
        if error.code in (400, 404, 410):
            logger.warning("Dropping Manifold market %s: detail/history HTTP %s", market["id"], error.code)
            return None
        raise
    groups = detail.get("groupSlugs") or []
    return build_question(
        source="manifold",
        market_id=market["id"],
        title=detail.get("question"),
        criteria=detail.get("textDescription", ""),
        opened=opened,
        closed=closed,
        resolved=resolution,
        outcome=(1 if detail["resolution"] == "YES" else 0) if resolved else None,
        history=history,
        volume=detail.get("volume"),
        category=groups[0] if groups else "other",
        url=detail.get("url", ""),
        play_money=True,
        scheduled=scheduled,
    )


def _question_tolerant(market: dict, resolved: bool) -> Question | None:
    try:
        return _question(market, resolved)
    except (URLError, TimeoutError, ValueError) as error:
        logger.warning("Dropping Manifold market %s: %s", market.get("id"), type(error).__name__)
        return None


def _fetch(resolved: bool, since: date | None, until: date, min_volume: float) -> list[Question]:
    candidates = []
    before_time = None
    seen = set()
    while True:
        page = get_json(
            f"{API}/search-markets",
            {
                "filter": "resolved" if resolved else "open",
                "contractType": "BINARY",
                "token": "MANA",
                "sort": "newest",
                "limit": PAGE_SIZE,
                "offset": 0,
                "beforeTime": before_time,
            },
        )
        if not isinstance(page, list):
            raise ValueError("Manifold search response must be a list")
        for market in page:
            identifier = market.get("id")
            if identifier in seen or not _is_binary(market, resolved):
                continue
            seen.add(identifier)
            timestamp = parse_datetime(market.get("resolutionTime") if resolved else market.get("closeTime"))
            if timestamp is None or timestamp.date() > until or (since and timestamp.date() < since):
                continue
            if isinstance(market.get("volume"), (int, float)) and market["volume"] >= min_volume:
                candidates.append(market)
        if len(page) < PAGE_SIZE:
            break
        next_time = page[-1].get("createdTime")
        if not isinstance(next_time, (int, float)) or (before_time is not None and next_time >= before_time):
            raise ValueError("Manifold search pagination did not advance")
        before_time = next_time
    with ThreadPoolExecutor(DETAIL_WORKERS) as pool:
        parsed = pool.map(lambda market: _question_tolerant(market, resolved), candidates)
        return [question for question in parsed if question is not None]


def fetch_resolved(since: date, until: date, min_volume: float = 100) -> list[Question]:
    """Fetch clean YES/NO resolutions in the inclusive UTC date range."""
    return _fetch(True, since, until, min_volume)


def fetch_open(resolving_before: date, min_volume: float = 100) -> list[Question]:
    """Fetch open binary markets closing by the inclusive UTC date."""
    return _fetch(False, datetime.now(UTC).date(), resolving_before, min_volume)
