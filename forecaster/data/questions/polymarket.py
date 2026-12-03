"""Polymarket Gamma markets and historical CLOB YES prices."""

import json
import logging
from datetime import UTC, date, datetime, time
from urllib.error import HTTPError

from forecaster.data.questions.records import build_question, parse_datetime, sample_forecast_date
from forecaster.data.questions.transport import get_json
from forecaster.schema import Question

logger = logging.getLogger(__name__)

GAMMA_URL = "https://gamma-api.polymarket.com/markets"
CLOB_URL = "https://clob.polymarket.com/prices-history"
PAGE_SIZE = 500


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
    tags = market.get("tags")
    if tags is None:
        try:
            tags = get_json(f"{GAMMA_URL}/{market['id']}/tags")
        except HTTPError as error:
            if error.code != 404:
                raise
            return "unknown"
    if not isinstance(tags, list):
        raise ValueError("Polymarket tags response must be a list")
    broad_categories = {"politics", "sports", "crypto", "economics", "finance", "science", "technology", "culture"}
    for tag in tags:
        if isinstance(tag, dict) and str(tag.get("slug", "")).lower() in broad_categories:
            return str(tag.get("label") or tag["slug"])
    return "unknown"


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
                "startTs": int(opened.timestamp()),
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
    )


def _fetch(*, fresh: bool, since: date | None, until: date) -> list[Question]:
    questions = []
    offset = 0
    seen = set()
    while True:
        params = {
            "closed": str(not fresh).lower(),
            "limit": PAGE_SIZE,
            "offset": offset,
            "order": "id",
            "ascending": "true",
        }
        if fresh:
            params.update(active="true", end_date_max=until.isoformat())
        markets = get_json(GAMMA_URL, params)
        if not isinstance(markets, list):
            raise ValueError("Polymarket markets response must be a list")
        if not markets:
            break
        new_ids = {str(market.get("id")) for market in markets if isinstance(market, dict)} - seen
        if not new_ids:
            raise ValueError("Polymarket pagination repeated a page")
        seen.update(new_ids)
        for market in markets:
            if not isinstance(market, dict):
                continue
            resolved = parse_datetime(
                market.get("endDate") if fresh else (market.get("closedTime") or market.get("resolvedTime"))
            )
            if resolved is None or resolved.date() > until or (since is not None and resolved.date() < since):
                continue
            question = parse_market(market, fresh=fresh)
            if question is not None:
                questions.append(question)
        offset += len(markets)
        if len(markets) < PAGE_SIZE:
            break
    return questions


def fetch_resolved(since: date, until: date) -> list[Question]:
    """Fetch clean binary resolutions in the inclusive UTC date range."""
    return _fetch(fresh=False, since=since, until=until)


def fetch_open(resolving_before: date) -> list[Question]:
    """Fetch open binary markets whose scheduled close is on or before the bound."""
    return _fetch(fresh=True, since=None, until=resolving_before)
