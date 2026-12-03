"""Kalshi public settled markets and historical YES-price candlesticks."""

import logging
from datetime import UTC, date, datetime, time, timedelta
from urllib.error import HTTPError
from urllib.parse import quote

from forecaster.data.questions.records import build_question, parse_datetime, sample_forecast_date
from forecaster.data.questions.transport import get_json
from forecaster.schema import Question

logger = logging.getLogger(__name__)

API_URL = "https://api.elections.kalshi.com/trade-api/v2"


def _settled_at(market: dict):
    return market.get("settlement_ts") or market.get("settlement_time") or market.get("settled_time")


def _event(market: dict) -> dict:
    if not market.get("event_ticker"):
        return {}
    try:
        payload = get_json(f"{API_URL}/events/{quote(market['event_ticker'], safe='')}")
    except HTTPError as error:
        if error.code != 404:
            raise
        logger.info("Kalshi event metadata unavailable (HTTP 404)")
        return {}
    if not isinstance(payload, dict) or not isinstance(payload.get("event"), dict):
        raise ValueError("Kalshi event response has no event object")
    return payload["event"]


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
                else (float(price["close"]) / (1 if archived else 100))
            )
        except (KeyError, TypeError, ValueError):
            continue
        if timestamp is not None:
            points.append((timestamp, probability))
    return points


def parse_market(market: dict, *, fresh: bool = False, archived: bool = False) -> Question | None:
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
    event = _event(market) if not market.get("category") or not market.get("title") else {}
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
    )


def _fetch(*, fresh: bool, since: date | None, until: date, archived: bool = False) -> list[Question]:
    questions = []
    cursor = ""
    seen_cursors = set()
    while True:
        params = {"limit": 1000, "mve_filter": "exclude"}
        if not archived:
            params["status"] = "open" if fresh else "settled"
            if not fresh:
                params["min_settled_ts"] = int(datetime.combine(since, time.min, UTC).timestamp()) - 1
                params["max_settled_ts"] = int(datetime.combine(until + timedelta(days=1), time.min, UTC).timestamp())
        if cursor:
            params["cursor"] = cursor
        payload = get_json(f"{API_URL}/{'historical/' if archived else ''}markets", params)
        if not isinstance(payload, dict) or not isinstance(payload.get("markets"), list):
            raise ValueError("Kalshi markets response has no markets list")
        for market in payload["markets"]:
            if not isinstance(market, dict):
                continue
            resolved = parse_datetime(
                (market.get("expected_expiration_time") or market.get("close_time")) if fresh else _settled_at(market)
            )
            if resolved is None or resolved.date() > until or (since is not None and resolved.date() < since):
                continue
            question = parse_market(market, fresh=fresh, archived=archived)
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
    live = _fetch(fresh=False, since=since, until=until)
    archived = _fetch(fresh=False, since=since, until=until, archived=True)
    return list({question.id: question for question in [*archived, *live]}.values())


def fetch_open(resolving_before: date) -> list[Question]:
    """Fetch open binary markets scheduled to close on or before the bound."""
    return _fetch(fresh=True, since=None, until=resolving_before)
