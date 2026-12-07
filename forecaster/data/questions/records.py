"""UTC dates, seeded forecast sampling and canonical market records."""

import hashlib
import math
import random
from datetime import UTC, date, datetime, time, timedelta

from forecaster.schema import Question


def parse_datetime(value) -> datetime | None:
    """Return an aware UTC timestamp; reject malformed and timezone-free timestamps."""
    try:
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, date):
            parsed = datetime.combine(value, time.min, UTC)
        elif isinstance(value, (int, float)):
            parsed = datetime.fromtimestamp(value / 1000 if abs(value) > 100_000_000_000 else value, UTC)
        elif isinstance(value, str):
            parsed = (
                datetime.fromisoformat(value.replace("Z", "+00:00"))
                if len(value) != 10
                else datetime.combine(date.fromisoformat(value), time.min, UTC)
            )
        else:
            return None
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else None
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def sample_forecast_date(open_date: date, close_date: date, market_id: str, seed: int = 1234) -> date:
    """Sample a calendar day uniformly in the inclusive 20–80% lifetime window."""
    days = (close_date - open_date).days
    first, last = math.ceil(days * 0.2), math.floor(days * 0.8)
    if days <= 0 or first > last:
        raise ValueError("Market lifetime has no day in the 20–80% window")
    digest = hashlib.sha256(f"{seed}:{market_id}".encode()).digest()
    return open_date + timedelta(days=random.Random(int.from_bytes(digest, "big")).randint(first, last))


def probability_before(points: list[tuple[datetime, float]], cutoff: date) -> float | None:
    """Read the latest finite price strictly before UTC midnight on the forecast day."""
    boundary = datetime.combine(cutoff, time.min, UTC)
    usable = []
    for timestamp, price in points:
        parsed = parse_datetime(timestamp)
        try:
            value = float(price)
        except (ValueError, TypeError):
            continue
        if parsed is not None and parsed < boundary and math.isfinite(value) and 0 <= value <= 1:
            usable.append((parsed, value))
    return max(usable, key=lambda point: point[0])[1] if usable else None


def build_question(
    *,
    source,
    market_id,
    title,
    criteria,
    opened,
    closed,
    resolved,
    outcome,
    history,
    volume,
    category,
    url,
    play_money=False,
    seed=1234,
    scheduled=None,
) -> Question | None:
    """Normalize a market; missing dates, historical prices and ambiguous outcomes are dropped.

    ``scheduled`` is the planned end when ``closed`` was cut short by an early resolution.
    """
    timestamps = [parse_datetime(v) for v in (opened, closed, resolved)]
    if (
        any(v is None for v in timestamps)
        or outcome not in (None, 0, 1)
        or not isinstance(title, str)
        or not title.strip()
    ):
        return None
    start, close, resolution = timestamps
    if not start < close <= resolution:
        return None
    identifier = f"{source}:{market_id}"
    try:
        forecast = sample_forecast_date(start.date(), close.date(), identifier, seed)
    except ValueError:
        return None
    price = probability_before(history, forecast)
    if price is None:
        return None
    try:
        amount = float(volume) if volume is not None else None
    except (TypeError, ValueError):
        amount = None
    planned = parse_datetime(scheduled)
    return Question(
        id=identifier,
        source=source,
        title=title.strip(),
        criteria=str(criteria or ""),
        open_date=start.date(),
        close_date=close.date(),
        resolve_date=resolution.date(),
        forecast_date=forecast,
        outcome=outcome,
        market_prob=price,
        volume=amount,
        category=str(category or "other").lower().strip(),
        dedupe_group="",
        split="",
        play_money=play_money,
        url=str(url),
        scheduled_close_date=max(planned, close).date() if planned is not None else close.date(),
    )
