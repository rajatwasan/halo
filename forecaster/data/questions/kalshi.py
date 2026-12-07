"""Kalshi public settled markets and historical YES-price candlesticks."""

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time, timedelta
from urllib.error import HTTPError, URLError
from urllib.parse import quote

from forecaster.data.questions.records import build_question, parse_datetime, sample_forecast_date
from forecaster.data.questions.transport import get_json
from forecaster.schema import Question

logger = logging.getLogger(__name__)

API_URL = "https://api.elections.kalshi.com/trade-api/v2"
PAGE_SIZE = 200
HISTORY_WINDOW = timedelta(days=30)
HISTORY_WORKERS = 4


def _settled_at(market: dict):
    return market.get("settlement_ts") or market.get("settlement_time") or market.get("settled_time")


def _archive_cutoff() -> datetime:
    """Markets settled before this instant serve candlesticks only from the historical endpoint."""
    payload = get_json(f"{API_URL}/historical/cutoff")
    cutoff = parse_datetime(payload.get("market_settled_ts")) if isinstance(payload, dict) else None
    if cutoff is None:
        raise ValueError("Kalshi historical cutoff response has no market_settled_ts")
    return cutoff


def _candle_probability(candle: dict, archived: bool) -> float | None:
    """Read the YES close; a day without trades carries the previous price or the quote midpoint."""
    price = candle.get("price") if isinstance(candle.get("price"), dict) else {}
    try:
        if price.get("close_dollars") is not None:
            return float(price["close_dollars"])
        if price.get("close") is not None:
            return float(price["close"]) / (1 if archived else 100)
        if price.get("previous_dollars") is not None:
            return float(price["previous_dollars"])
        bid, ask = candle.get("yes_bid") or {}, candle.get("yes_ask") or {}
        return (float(bid["close_dollars"]) + float(ask["close_dollars"])) / 2
    except (KeyError, TypeError, ValueError):
        return None


def _history(market: dict, opened: datetime, forecast: date, archived: bool) -> list[tuple[datetime, float]]:
    ticker = str(market["ticker"])
    series = market.get("series_ticker") or ticker.split("-", 1)[0]
    url = (
        f"{API_URL}/historical/markets/{quote(ticker, safe='')}/candlesticks"
        if archived
        else f"{API_URL}/series/{quote(series, safe='')}/markets/{quote(ticker, safe='')}/candlesticks"
    )
    cutoff = int(datetime.combine(forecast, time.min, UTC).timestamp())
    try:
        payload = get_json(
            url,
            {
                "start_ts": max(int(opened.timestamp()), cutoff - int(HISTORY_WINDOW.total_seconds())),
                "end_ts": cutoff - 1,
                "period_interval": 1440,
            },
        )
    except HTTPError as error:
        if error.code not in {400, 404}:
            raise
        logger.info("Kalshi candlesticks unavailable (HTTP %s)", error.code)
        return []
    if not isinstance(payload, dict) or not isinstance(payload.get("candlesticks"), list):
        raise ValueError("Kalshi candlesticks response has no candlesticks list")
    points = []
    for candle in payload["candlesticks"]:
        if not isinstance(candle, dict):
            continue
        timestamp = parse_datetime(candle.get("end_period_ts"))
        probability = _candle_probability(candle, archived)
        if timestamp is not None and probability is not None:
            points.append((timestamp, probability))
    return points


def parse_market(
    market: dict, *, fresh: bool = False, archived: bool = False, event: dict | None = None
) -> Question | None:
    """Return a binary market with a real settlement date and historical price, or None."""
    if market.get("market_type") != "binary" or market.get("is_provisional") is True:
        return None
    result = market.get("result", "")
    if fresh:
        if market.get("status") not in {"open", "active"} or result:
            return None
        outcome = None
    else:
        if market.get("status") not in {"settled", "finalized"} or result not in {"yes", "no"}:
            return None
        outcome = int(result == "yes")
    opened = parse_datetime(market.get("open_time"))
    closed = parse_datetime(market.get("close_time"))
    resolved = (
        parse_datetime(market.get("expected_expiration_time") or market.get("close_time"))
        if fresh
        else (parse_datetime(_settled_at(market)))
    )
    market_id = market.get("ticker")
    if not market_id or opened is None or closed is None or resolved is None:
        return None
    try:
        forecast = sample_forecast_date(opened.date(), closed.date(), f"kalshi:{market_id}")
    except ValueError:
        return None
    event = event or {}
    # An early settlement ends the forecast window before the scheduled close.
    scheduled, closed = closed, min(closed, resolved)
    title = market.get("title") or event.get("title", "")
    yes_title = market.get("yes_sub_title", "")
    if yes_title and yes_title.lower() not in title.lower() and yes_title.lower() not in {"yes", "no"}:
        title = f"{title}: {yes_title}" if title else yes_title
    return build_question(
        source="kalshi",
        market_id=market_id,
        title=title,
        criteria="\n\n".join(filter(None, [market.get("rules_primary"), market.get("rules_secondary")])),
        opened=opened,
        closed=closed,
        resolved=resolved,
        outcome=outcome,
        history=_history(market, opened, forecast, archived),
        volume=market.get("volume_fp", market.get("volume")),
        category=market.get("category") or event.get("category", "unknown"),
        url=f"https://kalshi.com/markets/{market_id.lower()}",
        scheduled=scheduled,
    )


def _parse_tolerant(market: dict, event: dict, fresh: bool, archive_cutoff: datetime) -> Question | None:
    settled = parse_datetime(_settled_at(market))
    archived = not fresh and settled is not None and settled < archive_cutoff
    try:
        question = parse_market(market, fresh=fresh, archived=archived, event=event)
        if question is None and not fresh:
            # Near the cutoff either endpoint may hold the candlesticks.
            question = parse_market(market, fresh=fresh, archived=not archived, event=event)
        return question
    except (URLError, TimeoutError, ValueError) as error:
        logger.warning("Dropping Kalshi market %s: %s", market.get("ticker"), type(error).__name__)
        return None


def _fetch(*, fresh: bool, since: date | None, until: date, min_volume: float) -> list[Question]:
    candidates = []
    cursor = ""
    seen_cursors = set()
    while True:
        params = {"limit": PAGE_SIZE, "status": "open" if fresh else "settled", "with_nested_markets": "true"}
        if since is not None:
            params["min_close_ts"] = int(datetime.combine(since, time.min, UTC).timestamp())
        if cursor:
            params["cursor"] = cursor
        payload = get_json(f"{API_URL}/events", params)
        if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
            raise ValueError("Kalshi events response has no events list")
        for event in payload["events"]:
            if not isinstance(event, dict):
                continue
            for market in event.get("markets") or []:
                if not isinstance(market, dict):
                    continue
                resolved = parse_datetime(
                    (market.get("expected_expiration_time") or market.get("close_time"))
                    if fresh
                    else _settled_at(market)
                )
                if resolved is None or resolved.date() > until or (since is not None and resolved.date() < since):
                    continue
                try:
                    volume = float(market.get("volume_fp") or market.get("volume") or 0)
                except (TypeError, ValueError):
                    continue
                if volume >= min_volume:
                    candidates.append((market, event))
        cursor = payload.get("cursor", "")
        if not cursor:
            break
        if cursor in seen_cursors:
            raise ValueError("Kalshi pagination repeated a cursor")
        seen_cursors.add(cursor)
    archive_cutoff = _archive_cutoff()
    with ThreadPoolExecutor(HISTORY_WORKERS) as pool:
        parsed = pool.map(lambda pair: _parse_tolerant(pair[0], pair[1], fresh, archive_cutoff), candidates)
        return [question for question in parsed if question is not None]


def fetch_resolved(since: date, until: date, min_volume: float = 100) -> list[Question]:
    """Fetch clean binary settlements in the inclusive UTC date range."""
    return _fetch(fresh=False, since=since, until=until, min_volume=min_volume)


def fetch_open(resolving_before: date, min_volume: float = 100) -> list[Question]:
    """Fetch open binary markets scheduled to close on or before the bound."""
    return _fetch(fresh=True, since=None, until=resolving_before, min_volume=min_volume)
