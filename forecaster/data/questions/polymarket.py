"""Polymarket Gamma markets and historical CLOB YES prices."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time, timedelta
from urllib.error import HTTPError, URLError

from forecaster.data.questions.records import build_question, parse_datetime, sample_forecast_date
from forecaster.data.questions.transport import get_json
from forecaster.schema import Question

logger = logging.getLogger(__name__)

GAMMA_URL = "https://gamma-api.polymarket.com/markets"
CLOB_URL = "https://clob.polymarket.com/prices-history"
PAGE_SIZE = 100
# The CLOB rejects a prices-history range much longer than two weeks.
HISTORY_WINDOW = timedelta(days=14)
HISTORY_WORKERS = 8


def _list(value) -> list:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return []
    return value if isinstance(value, list) else []


def _category(market: dict) -> str:
    if market.get("category"):
        return str(market["category"])
    labels = [
        str(tag.get("label") or tag.get("slug") or "") for tag in market.get("tags") or [] if isinstance(tag, dict)
    ]
    return " ".join(filter(None, labels)) or "unknown"


def _binary_outcome(market: dict, fresh: bool) -> tuple[int, int | None] | None:
    outcomes = [str(item).strip().lower() for item in _list(market.get("outcomes"))]
    if len(outcomes) != 2 or set(outcomes) != {"yes", "no"}:
        return None
    yes_index = outcomes.index("yes")
    if fresh:
        if market.get("closed") is not False or market.get("umaResolutionStatus", "") in {
            "resolved",
            "cancelled",
            "annulled",
        }:
            return None
        return yes_index, None
    if market.get("closed") is not True or market.get("umaResolutionStatus") != "resolved":
        return None
    try:
        prices = [float(item) for item in _list(market.get("outcomePrices"))]
    except (TypeError, ValueError):
        return None
    if sorted(prices) != [0.0, 1.0]:
        return None
    return yes_index, int(prices[yes_index])


def _history(token_id: str, opened: datetime, forecast: date) -> list[tuple[datetime, float]]:
    cutoff = int(datetime.combine(forecast, time.min, UTC).timestamp())
    try:
        payload = get_json(
            CLOB_URL,
            {
                "market": token_id,
                "startTs": max(int(opened.timestamp()), cutoff - int(HISTORY_WINDOW.total_seconds())),
                "endTs": cutoff - 1,
                "fidelity": 60,
            },
        )
    except HTTPError as error:
        if error.code not in {400, 404}:
            raise
        logger.info("Polymarket history unavailable (HTTP %s)", error.code)
        return []
    if not isinstance(payload, dict) or not isinstance(payload.get("history"), list):
        raise ValueError("Polymarket prices-history response has no history list")
    points = []
    for item in payload["history"]:
        if not isinstance(item, dict):
            continue
        timestamp = parse_datetime(item.get("t"))
        try:
            price = float(item["p"])
        except (KeyError, TypeError, ValueError):
            continue
        if timestamp is not None:
            points.append((timestamp, price))
    return points


def parse_market(market: dict, *, fresh: bool = False) -> Question | None:
    """Return a dated binary market with its pre-forecast YES history, or None."""
    binary = _binary_outcome(market, fresh)
    if binary is None:
        return None
    opened = parse_datetime(market.get("startDate") or market.get("createdAt"))
    closed = parse_datetime(market.get("endDate"))
    resolved = closed if fresh else parse_datetime(market.get("closedTime") or market.get("resolvedTime"))
    market_id = str(market.get("id", ""))
    tokens = _list(market.get("clobTokenIds"))
    if not market_id or opened is None or closed is None or resolved is None or len(tokens) != 2:
        return None
    # A market that resolves before its scheduled end stops being a forecast at resolution.
    scheduled, closed = closed, min(closed, resolved)
    try:
        forecast = sample_forecast_date(opened.date(), closed.date(), f"polymarket:{market_id}")
    except ValueError:
        return None
    yes_index, outcome = binary
    return build_question(
        source="polymarket",
        market_id=market_id,
        title=market.get("question", ""),
        criteria=market.get("description", ""),
        opened=opened,
        closed=closed,
        resolved=resolved,
        outcome=outcome,
        history=_history(str(tokens[yes_index]), opened, forecast),
        volume=market.get("volumeNum", market.get("volume")),
        category=_category(market),
        url=f"https://polymarket.com/event/{market.get('slug', market_id)}",
        scheduled=scheduled,
    )


def _parse_tolerant(market: dict, fresh: bool) -> Question | None:
    try:
        return parse_market(market, fresh=fresh)
    except (URLError, TimeoutError, ValueError) as error:
        logger.warning("Dropping Polymarket market %s: %s", market.get("id"), type(error).__name__)
        return None


def _fetch(*, fresh: bool, since: date | None, until: date, min_volume: float) -> list[Question]:
    candidates = []
    cursor = None
    seen_cursors = set()
    while True:
        params = {
            "closed": str(not fresh).lower(),
            "limit": PAGE_SIZE,
            "order": "id",
            "ascending": "true",
            "include_tag": "true",
            "volume_num_min": min_volume,
            "after_cursor": cursor,
        }
        if fresh:
            params.update(active="true", end_date_max=f"{until.isoformat()}T23:59:59Z")
        else:
            # Early resolutions close before endDate, so endDate bounds the resolution day from above.
            params["end_date_min"] = f"{since.isoformat()}T00:00:00Z"
        payload = get_json(f"{GAMMA_URL}/keyset", params)
        if not isinstance(payload, dict) or not isinstance(payload.get("markets"), list):
            raise ValueError("Polymarket keyset response has no markets list")
        for market in payload["markets"]:
            if not isinstance(market, dict):
                continue
            resolved = parse_datetime(
                market.get("endDate") if fresh else (market.get("closedTime") or market.get("resolvedTime"))
            )
            if resolved is None or resolved.date() > until or (since is not None and resolved.date() < since):
                continue
            candidates.append(market)
        cursor = payload.get("next_cursor")
        if len(seen_cursors) % 100 == 0:
            logger.info("Polymarket listing: %d pages, %d candidates", len(seen_cursors), len(candidates))
        if not cursor or not payload["markets"]:
            break
        if cursor in seen_cursors:
            raise ValueError("Polymarket pagination repeated a cursor")
        seen_cursors.add(cursor)
    logger.info("Polymarket: reading price history for %d candidates", len(candidates))
    with ThreadPoolExecutor(HISTORY_WORKERS) as pool:
        parsed = pool.map(lambda market: _parse_tolerant(market, fresh), candidates)
        return [question for question in parsed if question is not None]


def fetch_resolved(since: date, until: date, min_volume: float = 100) -> list[Question]:
    """Fetch clean binary resolutions in the inclusive UTC date range."""
    return _fetch(fresh=False, since=since, until=until, min_volume=min_volume)


def fetch_open(resolving_before: date, min_volume: float = 100) -> list[Question]:
    """Fetch open binary markets whose scheduled close is on or before the bound."""
    return _fetch(fresh=True, since=None, until=resolving_before, min_volume=min_volume)
