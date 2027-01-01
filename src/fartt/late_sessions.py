"""
Sessions the provider publishes late, or never.

A session missing from the cache may still come while at most
`PUBLISH_SESSIONS` newer ones have closed: whoever needs it waits. Once more
have closed and the provider, asked for it again, still doesn't have it, it
counts as a day without trading and the last close before it stands in. Pure
functions over cached data, no I/O.

"""

from collections.abc import Collection, Mapping, Sequence
from datetime import date

from fartt.data import Candle, publishing_since


def awaited_from(
    exchange: str, candles: Sequence[Candle], newest: date, updated: bool
) -> date:
    """
    The first session of a ticker that may still be published: one missing
    from `candles` before it never will be. An `updated` cache was asked for
    the sessions up to `newest`, its exchange's newest closed one; another
    only up to its last candle, and nothing counts as never published
    without any.

    """
    if updated:
        return publishing_since(exchange, newest)
    return publishing_since(exchange, candles[-1].date) if candles else date.min


def last_before(candles: Sequence[Candle], day: date) -> Candle | None:
    """The newest of `candles` (any order) before `day`."""
    return max((c for c in candles if c.date < day), key=lambda c: c.date, default=None)


def never_published_note(skipped: Mapping[str, Collection[date]]) -> str | None:
    """Names each ticker with the sessions a run passed over; None without any."""
    named = [
        f"{ticker} {', '.join(day.isoformat() for day in sorted(set(days)))}"
        for ticker, days in sorted(skipped.items())
        if days
    ]
    if not named:
        return None
    return (
        "Never published by the provider, so treated as days without trading "
        f"(the last close before them counts): {'; '.join(named)}."
    )
