from collections.abc import Callable, Collection
from datetime import date, timedelta
from typing import Any

import pytest

from fartt.data import (
    SECTORS,
    Candle,
    Dividend,
    Sector,
    calendar_for,
    session_before,
    sessions_in_range,
)
from fartt.sector_strength import (
    NoIndexReturn,
    SectorRow,
    SectorStrength,
    Series,
    calculate_sector_strength,
)
from tests.fakes import MARKET_CONFIG, stock_candle

NEWEST = date(2026, 10, 29)
MIDDLE_FROM = date(2026, 8, 3)  # 63 sessions before NEWEST on XAMS
START = date(2026, 5, 6)  # 126 sessions before NEWEST on XAMS
EUROPE = MARKET_CONFIG.sectors.europe.by_sector()
TECH = EUROPE["technology"]


def days_on(ticker: str, last: date = NEWEST, count: int = 140) -> list[date]:
    days = sessions_in_range(calendar_for(ticker), last - timedelta(days=400), last)
    return days[-count:]


def series(
    ticker: str,
    middle: float = 100.0,
    last: float = 100.0,
    days: list[date] | None = None,
    **changes: Any,
) -> Series:
    """Closes of 100, `middle` from the 3-month start on, `last` on the final day."""
    days = days or days_on(ticker)
    candles = [stock_candle(d, middle if d >= MIDDLE_FROM else 100.0) for d in days]
    candles[-1] = stock_candle(days[-1], last)
    fields: dict[str, Any] = {
        "ticker": ticker,
        "name": f"{ticker} name",
        "currency": "EUR",
        "exchange": calendar_for(ticker),
        "candles": candles,
        "dividends": [],
    }
    return Series(**(fields | changes))


def rising(ticker: str, slope: float, through: date = NEWEST) -> Series:
    days = days_on(ticker)
    candles = [
        stock_candle(d, 100.0 + slope * i) for i, d in enumerate(days) if d <= through
    ]
    return series(ticker)._replace(candles=candles)


INDEX = series("IMEU.AS", 105.0, 110.0)
STOCK = series("ASML.AS")

Funds = dict[Sector, tuple[str, Series | str]]


def funds(**changes: Series | str) -> Funds:
    """The European funds, flat at 100 unless `changes` says otherwise."""
    return {
        sector: (ticker, changes.get(sector, series(ticker)))
        for sector, ticker in EUROPE.items()
    }


def calculate(
    index: Series = INDEX,
    fund_data: Funds | None = None,
    stock: Series = STOCK,
    sector: Sector | None = "technology",
    rates: list[Candle] | None = None,
    newest: date = NEWEST,
) -> SectorStrength:
    return calculate_sector_strength(
        index, fund_data or funds(), stock, sector, rates, newest
    )


def row(result: SectorStrength, sector: Sector) -> SectorRow:
    return next(r for r in result.sectors if r.sector == sector)


def without(data: Series, dropped: Collection[date]) -> Series:
    return data._replace(candles=[c for c in data.candles if c.date not in dropped])


def behind(data: Series, count: int) -> Series:
    return data._replace(candles=list(data.candles)[:-count])


# Ranking


def test_sectors_are_ranked_by_6m_strength() -> None:
    # @AC1
    result = calculate(
        fund_data=funds(
            technology=series(TECH, 100.0, 120.0),
            energy=series(EUROPE["energy"], 130.0, 130.0),
        )
    )

    first, second, *rest = result.sectors
    assert (first.sector, first.rank, first.ticker) == ("energy", 1, "STN.PA")
    assert (first.strength_6m, first.strength_3m) == (0.2, -0.0476)
    assert (second.sector, second.rank) == ("technology", 2)
    assert (second.strength_6m, second.strength_3m) == (0.1, 0.1524)
    assert [r.sector for r in rest] == [
        s for s in SECTORS if s not in ("technology", "energy")
    ]
    assert [r.rank for r in rest] == list(range(3, 12))
    assert {r.strength_6m for r in rest} == {-0.1}
    six, three = result.periods["6m"], result.periods["3m"]
    assert (six.sessions, six.start, six.end) == (126, "2026-05-06", "2026-10-29")
    assert (three.sessions, three.start, three.end) == (63, "2026-08-03", "2026-10-29")
    assert result.is_current
    assert result.held_back_by == []
    assert (result.index.return_6m, result.index.return_3m) == (0.1, 0.0476)
    assert result.note is None


def test_the_stock_stands_beside_its_sector() -> None:
    # @AC2
    result = calculate(
        fund_data=funds(
            technology=series(TECH, 100.0, 120.0),
            energy=series(EUROPE["energy"], 130.0, 130.0),
        ),
        stock=series("ASML.AS", 100.0, 115.0),
    )

    stock = result.stock
    assert (stock.sector, stock.rank, stock.ranked) == ("technology", 2, 11)
    assert (stock.strength_6m, stock.strength_3m) == (0.05, 0.1024)
    assert (stock.sector_strength_6m, stock.sector_strength_3m) == (0.1, 0.1524)


def test_without_a_sector_the_ranking_stands() -> None:
    # @AC3
    result = calculate(sector=None)

    stock = result.stock
    assert (stock.sector, stock.rank) == (None, None)
    assert (stock.sector_strength_6m, stock.sector_strength_3m) == (None, None)
    assert stock.strength_6m == -0.1
    assert stock.strength_3m is not None
    assert [r.rank for r in result.sectors] == list(range(1, 12))


# Returns


def test_paid_and_reinvested_dividends_give_the_same_strength() -> None:
    # @AC4
    paid = [Dividend(date(2026, 9, 1), 2.0)]
    result = calculate(
        fund_data=funds(
            technology=series(TECH, 100.0, 108.0, dividends=paid),
            energy=series(EUROPE["energy"], 100.0, 110.0),
        )
    )
    tech, energy = row(result, "technology"), row(result, "energy")
    assert (tech.strength_6m, tech.strength_3m) == (
        energy.strength_6m,
        energy.strength_3m,
    )

    index = series("IMEU.AS", 105.0, 108.0, dividends=paid)
    assert calculate(index=index).index.return_6m == 0.1


def test_a_dividend_on_the_start_day_doesnt_count_and_on_the_end_day_does() -> None:
    # @AC4
    start = series(TECH, dividends=[Dividend(START, 2.0)])
    end = series(TECH, dividends=[Dividend(NEWEST, 2.0)])

    assert row(
        calculate(fund_data=funds(technology=start)), "technology"
    ).strength_6m == (-0.1)
    assert row(
        calculate(fund_data=funds(technology=end)), "technology"
    ).strength_6m == (-0.08)


def test_a_missing_close_is_carried_from_up_to_5_sessions_back() -> None:
    fund = series(TECH, 100.0, 120.0)
    carried = calculate(fund_data=funds(technology=without(fund, [START])))
    assert row(carried, "technology").strength_6m == 0.1

    gap = sessions_in_range("XAMS", session_before("XAMS", START, 5), START)
    assert len(gap) == 6
    missing = row(
        calculate(fund_data=funds(technology=without(fund, gap))), "technology"
    )
    assert (missing.rank, missing.strength_6m) == (None, None)
    assert missing.note is not None and "2026-05-06" in missing.note


def test_a_ranked_fund_without_a_3m_return_says_why() -> None:
    gap = sessions_in_range("XAMS", session_before("XAMS", MIDDLE_FROM, 5), MIDDLE_FROM)

    result = calculate(fund_data=funds(technology=without(series(TECH), gap)))

    tech = row(result, "technology")
    assert tech.rank is not None
    assert (tech.strength_6m, tech.strength_3m) == (-0.1, None)
    assert tech.note is not None and "3m" in tech.note


def test_a_dividend_on_a_day_without_a_close_counts_once() -> None:
    fund = series(TECH, dividends=[Dividend(START, 2.0)])

    result = calculate(fund_data=funds(technology=without(fund, [START])))

    assert row(result, "technology").strength_6m == -0.08


def test_a_zero_close_is_a_missing_one() -> None:
    fund = series(TECH, 100.0, 120.0)
    zero = fund._replace(
        candles=[c._replace(close=0.0) if c.date == START else c for c in fund.candles]
    )

    assert calculate(fund_data=funds(technology=zero)) == calculate(
        fund_data=funds(technology=without(fund, [START]))
    )


# The window


def test_a_fund_behind_moves_the_window_for_all() -> None:
    # @AC5
    def all_of(through: Callable[[str], date]) -> SectorStrength:
        return calculate(
            index=rising("IMEU.AS", 0.05, through("IMEU.AS")),
            fund_data={
                sector: (ticker, rising(ticker, 0.01 * (k + 1), through(ticker)))
                for k, (sector, ticker) in enumerate(EUROPE.items())
            },
            stock=rising("ASML.AS", 0.2, through("ASML.AS")),
        )

    cut = date(2026, 10, 27)
    lagging = all_of(lambda ticker: cut if ticker == TECH else NEWEST)
    aligned = all_of(lambda ticker: cut)

    assert lagging.index == aligned.index
    assert lagging.periods == aligned.periods
    assert lagging.stock == aligned.stock
    assert lagging.sectors == aligned.sectors
    assert not lagging.is_current
    assert lagging.held_back_by == ["STK.PA"]


def test_5_sessions_behind_counts_and_6_doesnt() -> None:
    # @AC6
    fund = series(TECH)

    five = calculate(fund_data=funds(technology=behind(fund, 5)))
    six = calculate(fund_data=funds(technology=behind(fund, 6)))

    assert row(five, "technology").rank is not None
    assert five.periods["6m"].end == "2026-10-22"
    late = row(six, "technology")
    assert (late.rank, late.strength_6m, late.strength_3m) == (None, None, None)
    assert late.note is not None and "more than 5 sessions behind" in late.note
    assert six.periods["6m"].end == "2026-10-29"
    assert six.is_current


def test_the_stock_holds_the_window_back_too() -> None:
    two = calculate(stock=behind(STOCK, 2))
    six = calculate(stock=behind(STOCK, 6))

    assert two.held_back_by == ["ASML.AS"]
    assert not two.is_current
    assert (six.stock.strength_6m, six.stock.strength_3m) == (None, None)
    assert six.note is not None and "more than 5 sessions behind" in six.note
    assert six.is_current


def test_a_stale_index_is_named_alone() -> None:
    result = calculate(index=behind(INDEX, 2))

    assert result.held_back_by == ["IMEU.AS"]
    assert result.periods["6m"].end == "2026-10-27"
    assert not result.is_current


def test_a_holiday_on_the_stocks_exchange_isnt_stale() -> None:
    newest = date(2026, 5, 25)  # Whit Monday: Oslo is closed, Amsterdam open

    def flat(ticker: str) -> Series:
        return series(ticker, days=days_on(ticker, newest))

    stock = flat("EQNR.OL")
    assert stock.candles[-1].date == date(2026, 5, 22)

    result = calculate(
        index=flat("IMEU.AS"),
        fund_data={s: (t, flat(t)) for s, t in EUROPE.items()},
        stock=stock,
        newest=newest,
    )

    assert result.is_current
    assert result.held_back_by == []
    assert result.periods["6m"].end == "2026-05-25"
    assert result.stock.strength_6m == 0.0
    assert result.stock.strength_3m == 0.0


def test_a_fund_too_young_to_rank_doesnt_hold_the_window_back() -> None:
    # @AC6
    days = days_on(TECH, date(2026, 10, 27), 100)

    result = calculate(fund_data=funds(technology=series(TECH, days=days)))

    young = row(result, "technology")
    assert young.rank is None
    assert young.note is not None and days[0].isoformat() in young.note
    assert result.periods["6m"].end == "2026-10-29"
    assert result.is_current


# What can't be served


def test_a_fund_that_cant_be_served_keeps_its_reason() -> None:
    # @AC6
    result = calculate(fund_data=funds(technology="Yahoo no longer lists STK.PA"))

    last = result.sectors[-1]
    assert (last.sector, last.ticker, last.note) == (
        "technology",
        "STK.PA",
        "Yahoo no longer lists STK.PA",
    )
    assert (last.rank, last.strength_6m, last.strength_3m) == (None, None, None)
    assert [r.rank for r in result.sectors[:-1]] == list(range(1, 11))
    assert (result.stock.rank, result.stock.ranked) == (None, 10)
    assert result.note is not None and "technology" in result.note


def test_a_fund_in_another_currency_has_no_rank() -> None:
    # @AC6
    result = calculate(fund_data=funds(technology=series(TECH, currency="USD")))

    other = row(result, "technology")
    assert other.rank is None
    assert other.note is not None and "USD" in other.note and "EUR" in other.note


def test_an_index_without_6_months_raises() -> None:
    # @AC6
    index = series("IMEU.AS", days=days_on("IMEU.AS", count=100))

    with pytest.raises(NoIndexReturn, match="IMEU.AS"):
        calculate(index=index)


def test_a_young_stock_has_only_its_3m_strength() -> None:
    stock = series("ASML.AS", days=days_on("ASML.AS", count=100))

    result = calculate(stock=stock)

    assert result.stock.strength_6m is None
    assert result.stock.strength_3m is not None
    assert result.note is not None and "6m" in result.note
    assert result.stock.rank is not None


# Currency


def nok_rates(through: date = NEWEST) -> list[Candle]:
    """EUR/NOK: 10 until 2026-10-20, 12 from then on."""
    days = sessions_in_range("24/5", date(2026, 4, 1), through)
    return [stock_candle(d, 12.0 if d >= date(2026, 10, 20) else 10.0) for d in days]


def nok_stock(last: float, **changes: Any) -> Series:
    return series("EQNR.OL", 100.0, last, currency="NOK", **changes)


def test_a_stock_in_nok_is_compared_in_eur() -> None:
    # @AC2
    result = calculate(stock=nok_stock(120.0), rates=nok_rates())

    assert result.stock.strength_6m == -0.1
    assert result.note is None


def test_a_dividend_in_nok_is_converted_at_the_ends_rate() -> None:
    # @AC2
    stock = nok_stock(118.0, dividends=[Dividend(date(2026, 9, 1), 2.0)])

    assert calculate(stock=stock, rates=nok_rates()).stock.strength_6m == -0.1


def test_the_newest_rate_stands_in_before_the_days_close() -> None:
    recent = calculate(stock=nok_stock(120.0), rates=nok_rates(date(2026, 10, 28)))
    old = calculate(stock=nok_stock(120.0), rates=nok_rates(date(2026, 10, 23)))

    assert recent.stock.strength_6m == -0.1
    assert recent.note is not None and "2026-10-28" in recent.note
    assert (old.stock.strength_6m, old.stock.strength_3m) == (None, None)
    assert old.note is not None and "EUR/NOK" in old.note


def test_without_rates_the_stock_has_no_strength() -> None:
    result = calculate(stock=nok_stock(120.0), rates=[])

    assert (result.stock.strength_6m, result.stock.strength_3m) == (None, None)
    assert result.note is not None and "EUR/NOK" in result.note
    assert [r.rank for r in result.sectors] == list(range(1, 12))


def test_a_foreign_stock_against_a_non_eur_index_isnt_converted() -> None:
    result = calculate(
        index=INDEX._replace(currency="USD"),
        fund_data={s: (t, series(t, currency="USD")) for s, t in EUROPE.items()},
        stock=nok_stock(120.0),
        rates=None,
    )

    assert (result.stock.strength_6m, result.stock.strength_3m) == (None, None)
    assert result.note is not None
    assert "NOK" in result.note and "USD" in result.note
