"""The stock events against a horizon, as pure functions."""

from datetime import UTC, date, datetime
from typing import Any

import pytest

from fartt.company_events import StockEvents, calculate_stock_events
from fartt.data import CompanyEvents

# XAMS and XNYS have both closed 2026-10-29. Twenty sessions on, XAMS is at
# 2026-11-26 and XNYS, closed for Thanksgiving, at 2026-11-27.
NOW = datetime(2026, 10, 29, 21, 0, tzinfo=UTC)


def company(**changes: Any) -> CompanyEvents:
    fields: dict[str, Any] = {
        "is_fund": False,
        "next_earnings": date(2027, 1, 27),
        "earnings_estimated": False,
        "last_earnings": date(2026, 10, 14),
        "ex_dividend": date(2027, 2, 8),
    }
    return CompanyEvents(**(fields | changes))


def events(
    horizon: int = 20, exchange: str = "XAMS", now: datetime = NOW, **changes: Any
) -> StockEvents:
    return calculate_stock_events(company(**changes), exchange, horizon, now)


def test_dates_beyond_the_horizon_say_nothing() -> None:  # @AC1 @AC2
    result = events()

    assert result.model_dump(mode="json") == {
        "window": {"first": "2026-10-29", "last": "2026-11-26", "sessions": 20},
        "earnings": {"date": "2027-01-27", "estimated": False, "sessions_until": 62},
        "dividend": {
            "next_ex_date": "2027-02-08",
            "sessions_until": 70,
            "last_ex_date": None,
        },
        "warning": None,
        "note": None,
    }


def test_the_window_follows_the_exchanges_sessions() -> None:  # @AC1
    assert events(exchange="XNYS").window.last == date(2026, 11, 27)


@pytest.mark.parametrize(
    ("day", "horizon", "until", "warns"),
    [
        (date(2026, 10, 30), 20, 1, True),
        (date(2026, 11, 26), 20, 20, True),  # The horizon's last session
        (date(2026, 11, 27), 20, 21, False),
        (date(2026, 11, 27), 21, 21, True),
        (date(2026, 11, 26), 19, 20, False),
        (date(2026, 11, 7), 6, 7, False),  # A Saturday counts to Monday
        (date(2026, 11, 7), 7, 7, True),
    ],
)
def test_confirmed_earnings_warn_up_to_the_horizons_last_session(
    day: date, horizon: int, until: int, warns: bool
) -> None:  # @AC2
    result = events(horizon, next_earnings=day)

    assert result.earnings is not None
    assert result.earnings.sessions_until == until
    if not warns:
        assert result.warning is None
        return
    assert result.warning == (
        f"Earnings fall inside the horizon: {day.isoformat()}, {until} "
        f"session{'' if until == 1 else 's'} after the newest closed session. "
        "They can gap the price through a stop."
    )


def test_an_estimate_inside_the_horizon_says_it_can_move() -> None:  # @AC3
    result = events(next_earnings=date(2026, 11, 20), earnings_estimated=True)

    assert result.earnings is not None and result.earnings.estimated
    assert result.warning is not None
    assert result.warning.startswith("Earnings fall inside the horizon: 2026-11-20")
    assert result.warning.endswith("The date is an estimate and can move.")


@pytest.mark.parametrize(
    ("day", "after"),
    [
        (date(2026, 11, 27), "1 session"),
        (date(2026, 12, 3), "5 sessions"),
        (date(2026, 12, 4), None),
    ],
)
def test_an_estimate_just_after_the_horizon_may_fall_inside(
    day: date, after: str | None
) -> None:  # @AC3
    warning = events(next_earnings=day, earnings_estimated=True).warning

    if after is None:
        assert warning is None
        return
    assert warning == (
        f"Earnings may fall inside the horizon: {day.isoformat()} is {after} after "
        "its end on 2026-11-26, but the date is an estimate and can move."
    )


def test_earnings_on_the_newest_closed_session_are_still_ahead() -> None:  # @AC4
    # The source already gives the next quarter's estimate beside it.
    result = events(last_earnings=date(2026, 10, 29), earnings_estimated=True)

    assert result.earnings is not None
    assert result.earnings.model_dump(mode="json") == {
        "date": "2026-10-29",
        "estimated": False,
        "sessions_until": 0,
    }
    assert result.warning is not None
    assert "2026-10-29, 0 sessions after the newest closed session" in result.warning


def test_the_same_date_twice_keeps_the_estimate() -> None:  # @AC3
    day = date(2026, 11, 20)

    result = events(next_earnings=day, last_earnings=day, earnings_estimated=True)

    assert result.earnings is not None and result.earnings.estimated


@pytest.mark.parametrize("next_earnings", [None, date(2026, 10, 28)])
def test_without_a_date_ahead_earnings_are_unknown(
    next_earnings: date | None,
) -> None:  # @AC5
    result = events(next_earnings=next_earnings)

    assert result.earnings is None
    assert result.warning == (
        "The next earnings date is unknown. That doesn't mean there are none "
        "inside the horizon, which ends on 2026-11-26."
    )


def test_a_fund_has_no_warning_and_says_why() -> None:  # @AC5 @AC6
    result = events(
        is_fund=True, next_earnings=None, last_earnings=None, ex_dividend=None
    )

    assert (result.earnings, result.warning) == (None, None)
    assert result.note == (
        "No ex-dividend date ahead is announced. Funds don't report earnings."
    )


@pytest.mark.parametrize("day", [date(2026, 10, 30), date(2026, 11, 26)])
def test_an_ex_dividend_date_inside_the_horizon_is_a_note(day: date) -> None:  # @AC6
    result = events(ex_dividend=day)

    assert result.dividend.next_ex_date == day
    assert result.warning is None
    assert result.note == (
        f"The stock goes ex-dividend on {day.isoformat()}, inside the horizon: the "
        "price usually drops by about the dividend that day, which can reach a stop."
    )


@pytest.mark.parametrize("day", [None, date(2026, 8, 3), date(2026, 10, 29)])
def test_without_an_ex_dividend_date_ahead_none_is_announced(
    day: date | None,
) -> None:  # @AC6
    dividend, note = events(ex_dividend=day).dividend, events(ex_dividend=day).note

    assert (dividend.next_ex_date, dividend.sessions_until) == (None, None)
    assert dividend.last_ex_date == day
    assert note == "No ex-dividend date ahead is announced."


def test_a_running_session_is_one_session_ahead() -> None:  # @AC1
    # 12:00 UTC on 2026-10-30: XAMS is open, 2026-10-29 its newest closed one.
    now = datetime(2026, 10, 30, 12, 0, tzinfo=UTC)

    result = events(
        now=now, next_earnings=date(2026, 10, 30), ex_dividend=date(2026, 10, 30)
    )

    assert result.window.first == date(2026, 10, 29)
    assert result.earnings is not None and result.earnings.sessions_until == 1
    assert result.dividend.sessions_until == 1


def test_a_date_past_the_calendar_has_no_count() -> None:
    result = events(next_earnings=date(2100, 1, 4), earnings_estimated=True)

    assert result.earnings is not None
    assert result.earnings.sessions_until is None
    assert result.warning is None
