"""An open Polymarket or Kalshi market, read from its public API by url, as a ``Question`` forecast today."""

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, date, datetime

from forecaster.schema import Question

POLYMARKET_API = "https://gamma-api.polymarket.com"
KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"


class NotFound(LookupError):
    """The API has no market or event under that slug or ticker."""


def _get_json(url: str, params: dict | None = None) -> dict | list:
    if params:
        url += "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "forecaster-live/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise NotFound(url) from e
        raise


def _utc_date(value) -> date | None:
    if not isinstance(value, str) or not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone(UTC).date() if parsed.tzinfo else None


def _list(value) -> list:
    """Gamma sends list fields as JSON text; accept them parsed too."""
    return json.loads(value) if isinstance(value, str) else list(value or [])


def _float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def resolve_market_ref(url: str) -> tuple[str, str]:
    """``("polymarket", slug)`` or ``("kalshi", TICKER)`` from the last path segment of a market or event url."""
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    segments = [s for s in parsed.path.split("/") if s]
    if host == "polymarket.com" and len(segments) >= 2:
        return "polymarket", segments[-1]
    if host == "kalshi.com" and len(segments) >= 2:
        return "kalshi", segments[-1].upper()
    raise ValueError(
        f"{url!r} is not a Polymarket or Kalshi market url (polymarket.com/event/... or kalshi.com/markets/...)"
    )


def _question(*, source, market_id, title, criteria, opened, closes, resolves, price, volume, category, url, today):
    if opened is None or closes is None:
        raise ValueError(f"{source} market {market_id} has no open or close date")
    if closes <= today:
        raise ValueError(f"{source} market {market_id} closes on {closes}, not after today ({today})")
    return Question(
        id=f"{source}:{market_id}",
        source=source,
        title=str(title).strip(),
        criteria=str(criteria or ""),
        open_date=opened,
        close_date=closes,
        resolve_date=resolves or closes,
        forecast_date=today,
        outcome=None,
        market_prob=price,
        volume=volume,
        category=str(category or "unknown").lower().strip(),
        dedupe_group="",
        split="fresh",
        play_money=False,
        url=url,
    )


def polymarket_question(market: dict, today: date) -> Question:
    """The open YES/NO Gamma ``market`` as a question; raises ``ValueError`` on any other market."""
    outcomes = [str(o).strip().lower() for o in _list(market.get("outcomes"))]
    if sorted(outcomes) != ["no", "yes"]:
        raise ValueError(f"Polymarket market {market.get('slug')} is not YES/NO: outcomes {outcomes}")
    if market.get("closed") is not False or market.get("umaResolutionStatus") in ("resolved", "cancelled", "annulled"):
        raise ValueError(f"Polymarket market {market.get('slug')} is closed or resolved")
    prices = _list(market.get("outcomePrices"))
    price = _float(prices[outcomes.index("yes")]) if len(prices) == 2 else None
    closes = _utc_date(market.get("endDate"))
    return _question(
        source="polymarket",
        market_id=market["id"],
        title=market.get("question", ""),
        criteria=market.get("description"),
        opened=_utc_date(market.get("startDate") or market.get("createdAt")),
        closes=closes,
        resolves=closes,
        price=price,
        volume=_float(market.get("volumeNum", market.get("volume"))),
        category=market.get("category"),
        url=f"https://polymarket.com/market/{market.get('slug', market['id'])}",
        today=today,
    )


def kalshi_question(market: dict, today: date, category: str | None = None) -> Question:
    """The open binary Kalshi ``market`` as a question; raises ``ValueError`` on any other market."""
    if market.get("market_type") != "binary":
        raise ValueError(f"Kalshi market {market.get('ticker')} is {market.get('market_type')}, not binary")
    if market.get("status") not in ("open", "active") or market.get("result"):
        raise ValueError(f"Kalshi market {market.get('ticker')} is {market.get('status')}, not open")
    title = market.get("title") or ""
    yes = market.get("yes_sub_title") or ""
    if yes and yes.lower() not in title.lower() and yes.lower() not in ("yes", "no"):
        title = f"{title}: {yes}" if title else yes
    return _question(
        source="kalshi",
        market_id=market["ticker"],
        title=title,
        criteria="\n\n".join(filter(None, [market.get("rules_primary"), market.get("rules_secondary")])),
        opened=_utc_date(market.get("open_time")),
        closes=_utc_date(market.get("close_time")),
        resolves=_utc_date(market.get("expected_expiration_time")),
        price=_float(market.get("last_price_dollars")),
        volume=_float(market.get("volume_fp", market.get("volume"))),
        category=market.get("category") or category,
        url=f"https://kalshi.com/markets/{market['ticker'].lower()}",
        today=today,
    )


def _only_market(markets: list[dict], name: str, key: str) -> dict:
    if len(markets) != 1:
        options = ", ".join(str(m.get(key)) for m in markets) or "none"
        raise ValueError(f"{name} holds {len(markets)} markets ({options}); pass the url of one of them")
    return markets[0]


def fetch_open_question(url: str, today: date) -> tuple[Question, dict]:
    """Read the market at ``url`` (a market, or an event holding exactly one) and return it with its raw payload."""
    source, ref = resolve_market_ref(url)
    if source == "polymarket":
        found = _get_json(f"{POLYMARKET_API}/markets", {"slug": ref})
        if not found:
            events = _get_json(f"{POLYMARKET_API}/events", {"slug": ref})
            if not events:
                raise NotFound(f"Polymarket has no market or event with slug {ref!r}")
            open_markets = [m for m in events[0].get("markets", []) if m.get("closed") is False]
            found = [_only_market(open_markets, f"Polymarket event {ref!r}", "slug")]
        market = found[0]
        return polymarket_question(market, today), market
    try:
        market = _get_json(f"{KALSHI_API}/markets/{urllib.parse.quote(ref)}")["market"]
        category = None
    except NotFound:
        payload = _get_json(f"{KALSHI_API}/events/{urllib.parse.quote(ref)}", {"with_nested_markets": "true"})
        event = payload.get("event", {})
        market = _only_market(payload.get("markets") or event.get("markets", []), f"Kalshi event {ref}", "ticker")
        category = event.get("category")
    return kalshi_question(market, today, category), market
