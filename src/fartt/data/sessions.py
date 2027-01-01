import re
import warnings
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from functools import cache
from typing import NamedTuple

import exchange_calendars as xcals
from pandas.errors import Pandas4Warning

from fartt.data.provider import UnknownTicker, UnsupportedExchange

# How long after its scheduled close a session counts as closed, so the
# provider has finalised the day's candle.
CLOSE_MARGIN = timedelta(minutes=30)

# Ticker suffix (Yahoo's format) to exchange_calendars code. No suffix is a
# US listing; NYSE's calendar covers Nasdaq's sessions too.
SUFFIX_CALENDARS = {
    "": "XNYS",
    ".AS": "XAMS",
    ".PA": "XPAR",
    ".BR": "XBRU",
    ".LS": "XLIS",
    ".MI": "XMIL",
    ".IR": "XDUB",
    ".OL": "XOSL",
}

# Exchange rates in Yahoo's format (EURUSD=X) are tickers too, so scores can
# convert to euros from cached closes. They trade around the clock on
# weekdays: exchange_calendars' 24/5 calendar closes each day at midnight UTC.
# Not in SUFFIX_CALENDARS: an exchange rate isn't a stock to make calls on.
FX_SUFFIX = "=X"
FX_CALENDAR = "24/5"

# Letters, digits, dots and dashes, ending in `=X` for an exchange rate:
# every ticker in the universe, and nothing that could step outside a cache
# directory. `=` anywhere else (a future, GC=F) would pass for an NYSE stock.
_TICKER = re.compile(r"[A-Z0-9.\-]+(?:=X)?")


def normalise_ticker(ticker: str) -> str:
    """
    A ticker stripped and upper-cased, in Yahoo's format. Raises
    `UnknownTicker` for anything that can't be one (empty, or holding a
    character other than a letter, digit, `.` or `-`, apart from an `=X`
    ending), before it reaches a request or a file path.

    """
    normalised = ticker.strip().upper()
    if not _TICKER.fullmatch(normalised):
        raise UnknownTicker(
            f"'{ticker}' isn't a ticker. Use Yahoo's format: AAPL for a US "
            "listing, ASML.AS for Euronext Amsterdam."
        )
    return normalised


def calendar_for(ticker: str) -> str:
    """The exchange_calendars code for a ticker, from its suffix."""
    ticker = normalise_ticker(ticker)
    if ticker.endswith(FX_SUFFIX):
        return FX_CALENDAR
    dot = ticker.rfind(".")
    suffix = ticker[dot:] if dot != -1 else ""
    try:
        return SUFFIX_CALENDARS[suffix]
    except KeyError:
        supported = ", ".join(s for s in SUFFIX_CALENDARS if s)
        raise UnsupportedExchange(
            f"'{ticker}' is on an exchange outside the universe. Supported: US "
            f"tickers without a suffix (AAPL), and Euronext suffixes {supported}."
        ) from None


def fx_pair(currency: str) -> str | None:
    """
    The exchange rate's ticker that converts `currency` to euros
    (`EURUSD=X`: units of `currency` per euro), or `None` for the euro itself.

    """
    return None if currency == "EUR" else f"EUR{currency}{FX_SUFFIX}"


@contextmanager
def _without_pandas_deprecations() -> Generator[None]:
    # exchange_calendars (4.13.2, the latest) reads Series.values and
    # DatetimeIndex.values on time-zone-aware data, which pandas 3.1
    # deprecates, when it builds a calendar and when it first builds its
    # table of trading minutes. The warning is theirs and says nothing about
    # fartt, so it's silenced around those two calls only; drop this once a
    # release reads the values another way.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Pandas4Warning)
        yield


# A session the provider hasn't published once this many newer ones have
# closed is still waited for; once more have, it never will be.
PUBLISH_SESSIONS = 10


@cache
def exchange_calendar(exchange: str) -> xcals.ExchangeCalendar:
    """The exchange_calendars calendar for an exchange code, built once."""
    # get_calendar builds the whole session table, which is slow.
    with _without_pandas_deprecations():
        return xcals.get_calendar(exchange)


def newest_closed_session(exchange: str, now: datetime) -> date:
    """
    The most recent session of `exchange` that closed (plus `CLOSE_MARGIN`)
    at or before `now`, which must be timezone-aware. Weekends and the
    exchange's holidays are never sessions; early closes count.

    """
    calendar = exchange_calendar(exchange)
    local_date = now.astimezone(calendar.tz).date()
    session = calendar.date_to_session(local_date, direction="previous")
    while calendar.session_close(session) + CLOSE_MARGIN > now:
        session = calendar.previous_session(session)
    return session.date()


def missing_sessions(exchange: str, dates: Sequence[date]) -> list[date]:
    """
    Sessions of `exchange` between the earliest and latest of `dates` that
    aren't in `dates`, ascending. Weekends and the exchange's holidays are
    never missing. Dates before the calendar's first session (it reaches
    back about 20 years) aren't checked.

    """
    if len(dates) < 2:
        return []
    calendar = exchange_calendar(exchange)
    start = max(min(dates), calendar.first_session.date())
    end = max(dates)
    if start > end:
        return []
    present = set(dates)
    return [
        session.date()
        for session in calendar.sessions_in_range(start, end)
        if session.date() not in present
    ]


def last_session_of_week(exchange: str, day: date) -> date | None:
    """
    The last scheduled session of `exchange` in the ISO week (Monday to
    Sunday) that holds `day`. `None` when that week has no session, or when
    it lies outside the calendar's range (about 20 years back, a year ahead).

    """
    monday = day - timedelta(days=day.weekday())
    try:
        sessions = exchange_calendar(exchange).sessions_in_range(
            monday, monday + timedelta(days=6)
        )
    except ValueError:  # exchange_calendars' DateOutOfBounds
        return None
    return sessions[-1].date() if len(sessions) else None


def session_after(exchange: str, day: date, count: int) -> date:
    """
    The `count`-th session of `exchange` after `day` (a session itself),
    skipping weekends and the exchange's holidays.

    """
    return exchange_calendar(exchange).session_offset(day, count).date()


def next_session_to_open(exchange: str, moment: datetime) -> date:
    """
    The first session of `exchange` that opens after `moment` (timezone-aware);
    one that opens at exactly `moment` has opened already.

    """
    calendar = exchange_calendar(exchange)
    local_date = moment.astimezone(calendar.tz).date()
    session = calendar.date_to_session(local_date, direction="next")
    while calendar.session_open(session) <= moment:
        session = calendar.next_session(session)
    return session.date()


def session_before(exchange: str, day: date, count: int) -> date:
    """
    The `count`-th session of `exchange` before `day` (a session itself),
    skipping weekends and the exchange's holidays.

    """
    return exchange_calendar(exchange).session_offset(day, -count).date()


def publishing_since(exchange: str, last: date) -> date:
    """
    The first session of `exchange` the provider may still publish when it was
    asked for the sessions up to `last`: `PUBLISH_SESSIONS` before it.

    """
    return session_before(
        exchange, session_on_or_before(exchange, last), PUBLISH_SESSIONS
    )


def session_close(exchange: str, day: date) -> datetime:
    """When `day` (a session itself) closes on `exchange`, UTC. Short days count."""
    return exchange_calendar(exchange).session_close(day).astimezone(UTC)


def session_on_or_before(exchange: str, day: date) -> date:
    """The last session of `exchange` on or before `day`."""
    calendar = exchange_calendar(exchange)
    return calendar.date_to_session(day, direction="previous").date()


def sessions_in_range(exchange: str, start: date, end: date) -> list[date]:
    """The sessions of `exchange` from `start` to `end`, both included, ascending."""
    if start > end:
        return []
    window = exchange_calendar(exchange).sessions_in_range(start, end)
    return [session.date() for session in window]


def exchange_time(exchange: str, moment: datetime) -> datetime:
    """`moment` (timezone-aware) in the exchange's time zone."""
    return moment.astimezone(exchange_calendar(exchange).tz)


def exchange_date(exchange: str, moment: datetime) -> date:
    """The date `moment` (timezone-aware) falls on in the exchange's time zone."""
    return exchange_time(exchange, moment).date()


class MarketStatus(NamedTuple):
    open: bool
    next_open: datetime | None  # UTC; None while the exchange is open


def market_status(exchange: str, now: datetime) -> MarketStatus:
    """
    Whether `exchange` is trading at `now` (timezone-aware), and if not,
    when its next session opens. Weekends, holidays and early closes come
    from the exchange calendar.

    """
    calendar = exchange_calendar(exchange)
    minute = now.replace(second=0, microsecond=0)
    with _without_pandas_deprecations():
        is_open = calendar.is_open_on_minute(minute)
    if is_open:
        return MarketStatus(True, None)
    return MarketStatus(False, calendar.next_open(minute).astimezone(UTC))
