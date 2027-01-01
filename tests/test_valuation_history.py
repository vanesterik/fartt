"""A stock's valuation beside its own past."""

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

import pytest

from fartt.data import Candle, Split
from fartt.fundamentals import Kind
from fartt.valuation_history import (
    AgainstPast,
    PastRatio,
    ValuationHistory,
    calculate_valuation_history,
)
from tests.fakes import income_years, stock_candle, stock_fundamentals, yearly_sheets
from tests.test_server import sessions


def closes(count: int = 300, last: float = 125.0, close: float = 100.0) -> list[Candle]:
    days = sessions("XAMS", count)
    return [stock_candle(d, close) for d in days[:-1]] + [stock_candle(days[-1], last)]


def past(
    candles: list[Candle] | None = None,
    kind: Kind = "other",
    listing: str = "EUR",
    splits: Sequence[Split] = (),
    rates: Mapping[str, Sequence[Candle]] | None = None,
    **changes: Any,
) -> ValuationHistory:
    data = stock_fundamentals(**({"yearly_balance_sheets": yearly_sheets()} | changes))
    return calculate_valuation_history(
        data,
        kind,
        date(2026, 10, 29),
        candles or closes(),
        listing,
        splits,
        rates or {},
    )


def blocks(result: ValuationHistory) -> AgainstPast:
    assert result.against_past is not None
    return result.against_past


def reasons(result: ValuationHistory) -> dict[str, str]:
    return {m.field: m.reason for m in result.missing}


def test_each_ratio_against_its_own_past() -> None:  # @AC5
    result = past(closes(last=110.0))

    span: dict[str, Any] = {
        "start": date(2025, 8, 28), "end": date(2026, 10, 29),
        "sessions": 300, "left_out": 0, "position": 0.4983,
    }  # fmt: skip
    assert blocks(result) == AgainstPast(
        pe=PastRatio(now=23.4667, low=21.3333, median=24.5333, high=25.6, **span),
        pb=PastRatio(now=7.8222, low=7.1111, median=7.9111, high=8.0, **span),
        ev_to_ebitda=PastRatio(
            now=15.8667, low=14.4444, median=16.486, high=17.1053, **span
        ),
    )
    assert result.last_year == date(2025, 12, 31)
    assert (result.missing, result.warning) == ([], None)


@pytest.mark.parametrize(
    ("day", "ratio"), [(date(2026, 3, 30), 25.6), (date(2026, 3, 31), 21.3333)]
)
def test_a_year_is_known_from_90_days_after_it_ends(day: date, ratio: float) -> None:
    # @AC5
    days = sessions("XAMS", 260, last=day)
    block = blocks(past([stock_candle(d, 100.0) for d in days])).pe
    assert block is not None
    assert block.now == ratio


@pytest.mark.parametrize(("count", "given"), [(249, False), (250, True)])
def test_a_ratio_needs_250_sessions(count: int, given: bool) -> None:  # @AC5
    result = past(closes(count))

    assert (blocks(result).pe is not None) is given
    assert reasons(result) == (
        {}
        if given
        else dict.fromkeys(
            [f"against_past.{r}" for r in ("pe", "pb", "ev_to_ebitda")],
            "only 249 sessions have it; at least 250 are needed",
        )
    )


def test_sessions_on_a_loss_are_left_out() -> None:  # @AC5
    losses = income_years(net_income=[150, 240, 250, -5])

    result = past(closes(400), income_years=losses)

    block = blocks(result).pe
    assert block is not None
    assert (block.now, block.position) == (None, None)
    assert (block.low, block.median, block.high) == (25.6, 25.6, 25.6)
    assert (block.sessions, block.left_out) == (250, 150)
    assert (block.start, block.end) == (date(2025, 4, 7), date(2026, 3, 30))
    assert reasons(result) == {"against_past.pe.now": "not meaningful: a loss"}
    assert blocks(past(closes(300), income_years=losses)).pe is None


@pytest.mark.parametrize(
    ("shares", "given"),
    [(64, True), (80, True), (80.1, False), (51.2, True), (51.1, False), (None, False)],
)
def test_one_listed_share_must_be_one_ordinary_share(
    shares: float | None, given: bool
) -> None:  # @AC5
    sheets = yearly_sheets(ordinary_shares=[64, 64, 64, shares])

    result = past(yearly_balance_sheets=sheets)

    assert (result.against_past is not None) is given
    if not given:
        assert list(reasons(result)) == ["against_past"]
        assert "ordinary share" in reasons(result)["against_past"]


@pytest.mark.parametrize(
    "changes", [{"market_value": None}, {"price": None}, {"yearly_balance_sheets": ()}]
)
def test_an_unknown_share_count_means_no_past(changes: dict[str, Any]) -> None:
    # @AC5
    result = past(**changes)

    assert result.against_past is None
    assert "can't be checked" in reasons(result)["against_past"]


def test_a_split_after_the_fetch_changes_nothing() -> None:
    halved = closes(last=62.5, close=50.0)

    after = past(halved, splits=[Split(date(2026, 10, 30), 2.0)])

    assert blocks(after) == blocks(past())
    before = blocks(past(halved, splits=[Split(date(2026, 10, 29), 2.0)])).pe
    assert before is not None
    assert before.now == 13.3333


def test_a_bank_has_no_ev_to_ebitda() -> None:
    result = past(kind="bank")

    assert blocks(result).ev_to_ebitda is None
    assert blocks(result).pe is not None
    assert reasons(result) == {
        "against_past.ev_to_ebitda": "not meaningful for a bank or insurer"
    }


def fx(last: date, **values: float) -> dict[str, list[Candle]]:
    days = sessions("24/5", 340, last=last)
    return {
        f"EUR{currency}=X": [stock_candle(day, value) for day in days]
        for currency, value in values.items()
    }


def test_each_session_is_converted_at_its_own_rate() -> None:  # @AC5
    rates = fx(date(2026, 10, 29), NOK=10.0, USD=1.25)
    rates["EURNOK=X"] = [
        stock_candle(c.date, 20.0 if c.date < date(2026, 3, 31) else 10.0)
        for c in rates["EURNOK=X"]
    ]

    result = past(listing="NOK", rates=rates, currency="USD")

    block = blocks(result).pe
    assert block is not None
    # 100 NOK is 6.25 dollars at first and 12.5 later: 1.6 and 2.6667 times.
    assert (block.now, block.low, block.high) == (3.3333, 1.6, 3.3333)
    assert result.warning is None


@pytest.mark.parametrize(
    ("last", "now"), [(date(2026, 10, 24), 21.3333), (date(2026, 10, 23), None)]
)
def test_an_older_rate_stands_in_for_the_newest_sessions(
    last: date, now: float | None
) -> None:  # @AC5
    # A candle on the Saturday too, so that it is exactly 5 days old.
    rates = fx(date(2026, 10, 23), USD=1.25)
    if last.day == 24:
        rates["EURUSD=X"].append(stock_candle(last, 1.25))

    result = past(listing="USD", rates=rates, currency="EUR")

    block = blocks(result).pe
    assert block is not None
    assert block.now == now
    if now is None:
        assert reasons(result)["against_past.pe.now"] == (
            "no exchange rate from USD to EUR for 2026-10-29"
        )
    else:
        assert result.warning == (
            "The EUR/USD rate for 2026-10-29 isn't available yet; 2026-10-24's is used."
        )


@pytest.mark.parametrize(
    ("currency", "reason"),
    [
        (None, "the reporting currency isn't known"),
        ("USD", "no exchange rate from EUR to USD"),
    ],
)
def test_without_a_conversion_there_is_no_past(
    currency: str | None, reason: str
) -> None:
    result = past(currency=currency, rates={"EURUSD=X": []})

    assert result.against_past is None
    assert reasons(result) == {"against_past": reason}
