"""Kalshi public settled markets and historical YES-price candlesticks."""

import logging
from datetime import UTC, date, datetime, time
from urllib.error import HTTPError
from urllib.parse import quote

from forecaster.data.questions.records import build_question, parse_datetime, sample_forecast_date
from forecaster.data.questions.transport import get_json
from forecaster.schema import Question

logger = logging.getLogger(__name__)

API_URL = "https://api.elections.kalshi.com/trade-api/v2"


def _settled_at(market: dict):
    return market.get("settlement_ts") or market.get("settlement_time") or market.get("settled_time")


def _history(market: dict, opened: datetime, forecast: date) -> list[tuple[datetime, float]]:
    ticker = str(market["ticker"])
    series = market.get("series_ticker") or ticker.split("-", 1)[0]
    url = f"{API_URL}/series/{quote(series, safe='')}/markets/{quote(ticker, safe='')}/candlesticks"
    cutoff = int(datetime.combine(forecast, time.min, UTC).timestamp())
    try:
        payload = get_json(
            url,
            {
                "start_ts": int(opened.timestamp()),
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
        if not isinstance(candle, dict) or not isinstance(candle.get("price"), dict):
            continue
        timestamp = parse_datetime(candle.get("end_period_ts"))
        price = candle["price"]
        try:
            probability = (
                float(price["close_dollars"])
                if price.get("close_dollars") is not None
                else (float(price["close"]) / 100)
            )
        except (KeyError, TypeError, ValueError):
            continue
        if timestamp is not None:
            points.append((timestamp, probability))
    return points


def parse_market(market: dict, *, fresh: bool = False) -> Question | None:
    """Return a binary market with a real settlement date and historical price, or None."""
    if market.get("market_type") != "binary":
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
    resolved = closed if fresh else parse_datetime(_settled_at(market))
    market_id = market.get("ticker")
    if not market_id or opened is None or closed is None or resolved is None:
        return None
    try:
        forecast = sample_forecast_date(opened.date(), closed.date(), f"kalshi:{market_id}")
    except ValueError:
        return None
    return build_question(
        source="kalshi",
        market_id=market_id,
        title=market.get("title", ""),
        criteria="\n\n".join(filter(None, [market.get("rules_primary"), market.get("rules_secondary")])),
        opened=opened,
        closed=closed,
        resolved=resolved,
        outcome=outcome,
        history=_history(market, opened, forecast),
        volume=market.get("volume_fp", market.get("volume")),
        category=market.get("category", "unknown"),
        url=f"https://kalshi.com/markets/{market_id.lower()}",
    )


def _fetch(*, fresh: bool, since: date | None, until: date) -> list[Question]:
    questions = []
    cursor = ""
    seen_cursors = set()
    while True:
        params = {"status": "open" if fresh else "settled", "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        payload = get_json(f"{API_URL}/markets", params)
        if not isinstance(payload, dict) or not isinstance(payload.get("markets"), list):
            raise ValueError("Kalshi markets response has no markets list")
        for market in payload["markets"]:
            if not isinstance(market, dict):
                continue
            resolved = parse_datetime(market.get("close_time") if fresh else _settled_at(market))
            if resolved is None or resolved.date() > until or (since is not None and resolved.date() < since):
                continue
            question = parse_market(market, fresh=fresh)
            if question is not None:
                questions.append(question)
        cursor = payload.get("cursor", "")
        if not cursor:
            break
        if cursor in seen_cursors:
            raise ValueError("Kalshi pagination repeated a cursor")
        seen_cursors.add(cursor)
    return questions


def fetch_resolved(since: date, until: date) -> list[Question]:
    """Fetch clean binary settlements in the inclusive UTC date range."""
    return _fetch(fresh=False, since=since, until=until)


def fetch_open(resolving_before: date) -> list[Question]:
    """Fetch open binary markets scheduled to close on or before the bound."""
    return _fetch(fresh=True, since=None, until=resolving_before)
