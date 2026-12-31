"""
A stock's next earnings and ex-dividend dates against a call's horizon, as pure
functions over the provider's `CompanyEvents`.

The window runs from the newest closed session on the stock's exchange to the
horizon's last session, the `horizon_ends` a call recorded now would get. Only
earnings give a warning: they can gap a stock through its stop.

"""

from datetime import date, datetime
from typing import Annotated

from pydantic import BaseModel, Field

from fartt.data import (
    CompanyEvents,
    newest_closed_session,
    session_after,
    sessions_in_range,
)

# How many sessions past the horizon an estimated earnings date still warns.
ESTIMATE_MARGIN = 5


class HorizonWindow(BaseModel):
    first: date = Field(description="The newest closed session on the exchange.")
    last: date = Field(
        description="The horizon's last session: a call recorded now ends on it."
    )
    sessions: int = Field(description="The horizon, in sessions after first.")


class NextEarnings(BaseModel):
    date: Annotated[
        date, Field(description="When it reports, in the exchange's time zone.")
    ]
    estimated: bool = Field(
        description="True when the date is an estimate, which can move."
    )
    sessions_until: int | None = Field(
        description=(
            "Sessions after the newest closed one, up to and including the date; "
            "0 is the newest closed session, null a date past the exchange's "
            "known calendar."
        )
    )


class DividendDates(BaseModel):
    next_ex_date: date | None = Field(
        description="The next ex-dividend date, null when none is announced."
    )
    sessions_until: int | None = Field(
        description="Sessions until next_ex_date, counted as for earnings."
    )
    last_ex_date: date | None = Field(
        description=(
            "The last ex-dividend date, up to the newest closed session; null "
            "when unknown, as it is when the source gives the next one."
        )
    )


class StockEvents(BaseModel):
    window: HorizonWindow = Field(description="The sessions the horizon spans.")
    earnings: NextEarnings | None = Field(
        description=(
            "The next earnings from the newest closed session on, null when no "
            "date is known."
        )
    )
    dividend: DividendDates = Field(description="The stock's ex-dividend dates.")
    warning: str | None = Field(
        description=(
            "Earnings that fall, or may fall, inside the horizon, or whose date "
            "is unknown; else null."
        )
    )
    note: str | None = Field(
        description="What to know about the dividend, or about a fund; else null."
    )


def calculate_stock_events(
    data: CompanyEvents, exchange: str, horizon: int, now: datetime
) -> StockEvents:
    """The dates, warning and note of `data` over `horizon` sessions from `now`."""
    newest = newest_closed_session(exchange, now)
    window = HorizonWindow(
        first=newest,
        last=session_after(exchange, newest, horizon),
        sessions=horizon,
    )
    earnings = _next_earnings(data, exchange, newest)
    dividend = _dividend(data, exchange, newest)
    return StockEvents(
        window=window,
        earnings=earnings,
        dividend=dividend,
        warning=_warning(earnings, window, data.is_fund),
        note=_note(dividend, window, data.is_fund and earnings is None),
    )


def _sessions_until(exchange: str, newest: date, day: date) -> int | None:
    # For a `day` on or after `newest`; one without a session counts to the
    # next session.
    try:
        sessions = sessions_in_range(exchange, newest, day)
    except ValueError:
        return None
    after = sum(1 for session in sessions if session > newest)
    return after if day in sessions else after + 1


def _next_earnings(
    data: CompanyEvents, exchange: str, newest: date
) -> NextEarnings | None:
    ahead = [
        day
        for day in (data.next_earnings, data.last_earnings)
        if day is not None and day >= newest
    ]
    if not ahead:
        return None
    day = min(ahead)
    return NextEarnings(
        date=day,
        # The last report is never an estimate.
        estimated=data.earnings_estimated and day == data.next_earnings,
        sessions_until=_sessions_until(exchange, newest, day),
    )


def _dividend(data: CompanyEvents, exchange: str, newest: date) -> DividendDates:
    # One on the newest closed session is the last: the price already dropped.
    day = data.ex_dividend
    if day is not None and day > newest:
        return DividendDates(
            next_ex_date=day,
            sessions_until=_sessions_until(exchange, newest, day),
            last_ex_date=None,
        )
    return DividendDates(next_ex_date=None, sessions_until=None, last_ex_date=day)


def _count(sessions: int | None) -> str:
    return "1 session" if sessions == 1 else f"{sessions} sessions"


def _warning(
    earnings: NextEarnings | None, window: HorizonWindow, is_fund: bool
) -> str | None:
    if earnings is None:
        if is_fund:
            return None
        return (
            "The next earnings date is unknown. That doesn't mean there are none "
            f"inside the horizon, which ends on {window.last.isoformat()}."
        )
    day, until = earnings.date.isoformat(), earnings.sessions_until
    if earnings.date <= window.last:
        moves = " The date is an estimate and can move." if earnings.estimated else ""
        return (
            f"Earnings fall inside the horizon: {day}, {_count(until)} after the "
            "newest closed session. They can gap the price through a stop."
            f"{moves}"
        )
    if not earnings.estimated or until is None:
        return None
    past = until - window.sessions
    if past > ESTIMATE_MARGIN:
        return None
    return (
        f"Earnings may fall inside the horizon: {day} is {_count(past)} after its "
        f"end on {window.last.isoformat()}, but the date is an estimate and can move."
    )


def _note(
    dividend: DividendDates, window: HorizonWindow, reports_none: bool
) -> str | None:
    notes: list[str] = []
    if dividend.next_ex_date is None:
        notes.append("No ex-dividend date ahead is announced.")
    elif dividend.next_ex_date <= window.last:
        notes.append(
            f"The stock goes ex-dividend on {dividend.next_ex_date.isoformat()}, "
            "inside the horizon: the price usually drops by about the dividend "
            "that day, which can reach a stop."
        )
    if reports_none:
        notes.append("Funds don't report earnings.")
    return " ".join(notes) or None
