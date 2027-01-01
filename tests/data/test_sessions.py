import warnings
from datetime import UTC, date, datetime

import pytest
from pandas.errors import Pandas4Warning

from fartt.data import (
    MarketStatus,
    UnknownTicker,
    UnsupportedExchange,
    calendar_for,
    exchange_calendar,
    exchange_date,
    exchange_time,
    fx_pair,
    last_session_of_week,
    market_status,
    missing_sessions,
    newest_closed_session,
    next_session_to_open,
    normalise_ticker,
    session_after,
    session_before,
    session_close,
    session_on_or_before,
    sessions_in_range,
)


def utc(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def test_calendar_for_maps_suffixes() -> None:
    assert calendar_for("AAPL") == "XNYS"
    assert calendar_for("ASML.AS") == "XAMS"
    assert calendar_for("MC.PA") == "XPAR"
    assert calendar_for("asml.as") == "XAMS"


def test_calendar_for_rejects_unsupported_suffix() -> None:
    with pytest.raises(UnsupportedExchange, match=r"\.AS"):
        calendar_for("VOD.L")


def test_session_is_not_closed_within_the_margin() -> None:
    # XNYS closes 16:00 New York = 20:00 UTC on 2026-10-29 (EDT).
    assert newest_closed_session("XNYS", utc(2026, 10, 29, 20, 29)) == date(
        2026, 10, 28
    )
    assert newest_closed_session("XNYS", utc(2026, 10, 29, 20, 30)) == date(
        2026, 10, 29
    )


def test_weekend_falls_back_to_friday() -> None:
    assert newest_closed_session("XAMS", utc(2026, 10, 25, 12, 0)) == date(2026, 10, 23)


def test_holidays_are_not_sessions() -> None:
    # Good Friday 2026-04-03 on Euronext; Thanksgiving 2026-11-26 on NYSE.
    assert newest_closed_session("XAMS", utc(2026, 4, 3, 20, 0)) == date(2026, 4, 2)
    assert newest_closed_session("XNYS", utc(2026, 11, 26, 23, 0)) == date(2026, 11, 25)


def test_early_close_counts() -> None:
    # NYSE closes at 13:00 New York (18:00 UTC) on 2026-11-27, after Thanksgiving.
    assert newest_closed_session("XNYS", utc(2026, 11, 27, 18, 30)) == date(
        2026, 11, 27
    )


def test_normalise_ticker_strips_and_upper_cases() -> None:
    assert normalise_ticker(" asml.as ") == "ASML.AS"
    assert normalise_ticker("brk-b") == "BRK-B"


@pytest.mark.parametrize("ticker", ["", "../X", "A/B", "AAPL;rm"])
def test_normalise_ticker_rejects_what_cannot_be_a_ticker(ticker: str) -> None:
    with pytest.raises(UnknownTicker):
        normalise_ticker(ticker)


def test_calendar_for_ignores_surrounding_whitespace() -> None:
    assert calendar_for(" asml.as ") == "XAMS"


def test_holidays_and_weekends_are_not_gaps() -> None:
    # Euronext is closed on Good Friday and Easter Monday 2026; NYSE on Thanksgiving.
    assert missing_sessions("XAMS", [date(2026, 4, 2), date(2026, 4, 7)]) == []
    assert missing_sessions("XNYS", [date(2026, 11, 25), date(2026, 11, 27)]) == []


def test_a_missing_trading_day_is_a_gap() -> None:
    dates = [date(2026, 10, 26), date(2026, 10, 28)]

    assert missing_sessions("XNYS", dates) == [date(2026, 10, 27)]


def test_fewer_than_two_dates_have_no_gaps() -> None:
    assert missing_sessions("XNYS", []) == []
    assert missing_sessions("XNYS", [date(2026, 10, 26)]) == []


def test_dates_before_the_calendar_starts_are_not_checked() -> None:
    dates = [date(1980, 12, 12), date(2026, 10, 26), date(2026, 10, 27)]

    gaps = missing_sessions("XNYS", dates)

    assert gaps
    assert min(gaps).year >= 2000


def test_market_status_during_the_session() -> None:
    assert market_status("XNYS", utc(2026, 10, 29, 18, 0)) == MarketStatus(True, None)


def test_market_status_after_the_close() -> None:
    assert market_status("XNYS", utc(2026, 10, 29, 20, 30)) == MarketStatus(
        False, utc(2026, 10, 30, 13, 30)
    )


def test_market_status_on_a_weekend() -> None:
    # US daylight saving time ends on 2026-11-01, so Monday opens an hour later.
    assert market_status("XNYS", utc(2026, 10, 31, 12, 0)) == MarketStatus(
        False, utc(2026, 11, 2, 14, 30)
    )


def test_market_status_on_a_holiday() -> None:
    # Thanksgiving.
    assert market_status("XNYS", utc(2026, 11, 26, 15, 0)) == MarketStatus(
        False, utc(2026, 11, 27, 14, 30)
    )


def test_market_status_in_amsterdam() -> None:
    assert market_status("XAMS", utc(2026, 10, 29, 10, 0)).open is True


def test_exchange_date_is_the_date_on_the_exchange() -> None:
    # 01:00 UTC on the 30th is still the 29th in New York.
    assert exchange_date("XNYS", utc(2026, 10, 30, 1, 0)) == date(2026, 10, 29)
    assert exchange_date("XAMS", utc(2026, 10, 29, 23, 30)) == date(2026, 10, 30)


def test_last_session_of_a_normal_week() -> None:
    assert last_session_of_week("XAMS", date(2026, 10, 28)) == date(2026, 10, 30)


def test_last_session_of_a_week_ending_on_a_holiday() -> None:
    # Good Friday 2026 is 3 April: Euronext is closed.
    assert last_session_of_week("XAMS", date(2026, 3, 31)) == date(2026, 4, 2)


def test_a_weekend_day_belongs_to_its_iso_week() -> None:
    # Sunday 1 November is in the ISO week of Monday 26 October.
    assert last_session_of_week("XNYS", date(2026, 11, 1)) == date(2026, 10, 30)


def test_a_week_outside_the_calendar_is_unknown() -> None:
    assert last_session_of_week("XAMS", date(2056, 10, 28)) is None


def test_session_after_skips_the_weekend() -> None:
    assert session_after("XAMS", date(2026, 10, 30), 1) == date(2026, 11, 2)


def test_session_after_skips_thanksgiving() -> None:
    # Thanksgiving, 26 November 2026: NYSE is closed.
    assert session_after("XNYS", date(2026, 11, 20), 5) == date(2026, 11, 30)


def test_session_after_skips_easter() -> None:
    # Euronext closes on Good Friday 26 March and Easter Monday 29 March 2027.
    assert session_after("XAMS", date(2027, 3, 25), 1) == date(2027, 3, 30)


def test_session_after_reaches_60_sessions() -> None:
    expected = exchange_calendar("XNYS").session_offset("2026-11-04", 60).date()
    assert session_after("XNYS", date(2026, 11, 4), 60) == expected


def test_calendars_raise_no_pandas_deprecation_warning() -> None:
    # exchange_calendars 4.13.2 reads .values on time-zone-aware data, which
    # pandas 3.1 deprecates, building a calendar and its first minute lookup;
    # the warning is theirs, not fartt's.
    exchange_calendar.cache_clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", Pandas4Warning)
        newest_closed_session("XAMS", utc(2026, 10, 29, 21, 0))
        market_status("XAMS", utc(2026, 10, 29, 10, 0))


def test_an_fx_pair_is_a_ticker() -> None:
    assert normalise_ticker(" eurusd=x ") == "EURUSD=X"
    assert calendar_for("EURUSD=X") == "24/5"


@pytest.mark.parametrize(
    "ticker", ["A/B", "..\\X", "../x", "GC=F", "==", "=X", "EUR=USD=X", "A=XB"]
)
def test_paths_and_other_equals_signs_are_rejected(ticker: str) -> None:
    # `=` is only the ending of an exchange rate, so a future (GC=F) can't
    # pass for an NYSE stock.
    with pytest.raises(UnknownTicker):
        normalise_ticker(ticker)


def test_fx_pair() -> None:
    assert fx_pair("EUR") is None
    assert fx_pair("USD") == "EURUSD=X"
    assert fx_pair("NOK") == "EURNOK=X"


def test_the_24_5_calendar_closes_a_day_at_midnight_utc() -> None:
    assert newest_closed_session("24/5", utc(2026, 11, 4, 0, 29)) == date(2026, 11, 2)
    assert newest_closed_session("24/5", utc(2026, 11, 4, 0, 31)) == date(2026, 11, 3)


def test_session_on_or_before() -> None:
    assert session_on_or_before("XAMS", date(2027, 3, 26)) == date(2027, 3, 25)
    assert session_on_or_before("XAMS", date(2026, 11, 3)) == date(2026, 11, 3)
    assert session_on_or_before("XAMS", date(2026, 11, 8)) == date(2026, 11, 6)


def test_sessions_in_range_includes_both_ends_and_skips_the_weekend() -> None:
    # Friday 2026-10-30 to Tuesday 2026-11-03 on Euronext Amsterdam.
    assert sessions_in_range("XAMS", date(2026, 10, 30), date(2026, 11, 3)) == [
        date(2026, 10, 30),
        date(2026, 11, 2),
        date(2026, 11, 3),
    ]


def test_sessions_in_range_is_empty_when_it_starts_after_it_ends() -> None:
    assert sessions_in_range("XAMS", date(2026, 11, 3), date(2026, 11, 2)) == []


def test_session_before_skips_weekends_and_holidays() -> None:
    assert session_before("XAMS", date(2026, 10, 29), 126) == date(2026, 5, 6)
    assert session_before("XNYS", date(2026, 10, 29), 126) == date(2026, 4, 30)


@pytest.mark.parametrize(("exchange", "hour"), [("XNYS", 14), ("XAMS", 20)])
def test_exchange_time_is_the_moment_in_the_exchanges_zone(
    exchange: str, hour: int
) -> None:
    local = exchange_time(exchange, utc(2027, 1, 27, 19, 0))

    assert (local.date(), local.hour, local.minute) == (date(2027, 1, 27), hour, 0)


def test_session_close_is_the_scheduled_close_in_utc() -> None:  # @AC2
    assert session_close("XAMS", date(2026, 10, 28)) == utc(2026, 10, 28, 16, 30)
    # A short day before Christmas.
    assert session_close("XNYS", date(2026, 12, 24)) == utc(2026, 12, 24, 18, 0)


@pytest.mark.parametrize(
    ("exchange", "moment", "expected"),
    [
        # Amsterdam opens at 09:00 CEST, 07:00 UTC; 2026-10-02 is a Friday
        ("XAMS", datetime(2026, 10, 2, 6, 59, 59, tzinfo=UTC), date(2026, 10, 2)),
        ("XAMS", datetime(2026, 10, 2, 7, 0, tzinfo=UTC), date(2026, 10, 5)),
        ("XAMS", datetime(2026, 10, 2, 14, 0, tzinfo=UTC), date(2026, 10, 5)),
        ("XAMS", datetime(2026, 10, 2, 15, 45, tzinfo=UTC), date(2026, 10, 5)),
        ("XAMS", datetime(2026, 10, 3, 12, 0, tzinfo=UTC), date(2026, 10, 5)),
        # Good Friday and Easter Monday
        ("XAMS", datetime(2027, 3, 25, 21, 0, tzinfo=UTC), date(2027, 3, 30)),
        # Still 1 October in New York, which opens at 13:30 UTC
        ("XNYS", datetime(2026, 10, 2, 1, 0, tzinfo=UTC), date(2026, 10, 2)),
        ("XNYS", datetime(2026, 10, 2, 13, 29, tzinfo=UTC), date(2026, 10, 2)),
        ("XNYS", datetime(2026, 10, 2, 13, 30, tzinfo=UTC), date(2026, 10, 5)),
    ],
)
def test_next_session_to_open(exchange: str, moment: datetime, expected: date) -> None:
    assert next_session_to_open(exchange, moment) == expected
