from datetime import date

from fartt.data import publishing_since, session_before
from fartt.late_sessions import awaited_from, last_before, never_published_note
from tests.fakes import stock_candle

NEWEST = date(2026, 10, 29)
TEN_BACK = date(2026, 10, 15)  # XAMS has no holiday in between


def test_a_session_is_awaited_while_10_newer_ones_have_closed() -> None:
    # @AC4
    assert session_before("XAMS", NEWEST, 10) == TEN_BACK
    assert publishing_since("XAMS", NEWEST) == TEN_BACK


def test_publishing_since_takes_a_day_without_a_session() -> None:
    saturday = date(2026, 10, 31)

    assert publishing_since("XAMS", saturday) == date(2026, 10, 16)


def test_a_ticker_that_couldnt_be_updated_awaits_from_its_last_candle() -> None:
    # @AC4
    candles = [stock_candle(date(2026, 10, 14)), stock_candle(date(2026, 10, 15))]

    assert awaited_from("XAMS", candles, NEWEST, updated=True) == TEN_BACK
    assert awaited_from("XAMS", candles, NEWEST, updated=False) == date(2026, 10, 1)
    assert awaited_from("XAMS", [], NEWEST, updated=False) == date.min


def test_last_before_is_the_newest_earlier_candle() -> None:
    candles = [stock_candle(date(2026, 10, 14)), stock_candle(date(2026, 10, 15))]

    assert last_before(candles, date(2026, 10, 16)) == candles[1]
    assert last_before(candles, date(2026, 10, 15)) == candles[0]
    assert last_before(candles, date(2026, 10, 14)) is None


def test_the_note_names_each_ticker_and_its_sessions_once() -> None:
    # @AC7
    first, second = date(2026, 10, 1), date(2026, 10, 2)

    assert never_published_note({}) is None
    assert never_published_note({"ASML.AS": []}) is None
    assert never_published_note({"IWDA.AS": [first], "ASML.AS": [second, first]}) == (
        "Never published by the provider, so treated as days without trading "
        "(the last close before them counts): ASML.AS 2026-10-01, 2026-10-02; "
        "IWDA.AS 2026-10-01."
    )
