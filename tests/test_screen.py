from pathlib import Path
from typing import Any

import pytest

from fartt.data import MarketName, ScreenedStock
from fartt.screen import MarketScreen, calculate_screen
from fartt.screen_config import (
    SCREEN_FILE,
    ScreenThresholds,
    load_screen_config,
)
from tests.fakes import screened_stock

THRESHOLDS = load_screen_config(
    Path(__file__).resolve().parents[1] / "assets" / SCREEN_FILE
).thresholds
RATES = {"EUR": 1.0, "USD": 1.25, "NOK": 10.0}


def screen(
    europe: list[ScreenedStock] | None = None,
    us: list[ScreenedStock] | None = None,
    thresholds: ScreenThresholds = THRESHOLDS,
    open_calls: dict[str, int] | None = None,
) -> dict[MarketName, MarketScreen]:
    return calculate_screen(
        {"us": us or [], "europe": europe or []}, thresholds, RATES, open_calls or {}
    )


def tickers(market: MarketScreen) -> list[str]:
    assert market.stocks is not None
    return [stock.ticker for stock in market.stocks]


def test_the_strongest_ten_are_listed_in_order() -> None:
    # @AC1
    numbers = [5, 12, 1, 9, 3, 11, 7, 2, 10, 4, 8, 6]
    stocks = [screened_stock(f"T{n}.AS", return_1y=n / 100) for n in numbers]

    result = screen(europe=stocks)

    europe = result["europe"]
    assert europe.passed == 12
    assert europe.stocks is not None
    assert [s.rank for s in europe.stocks] == list(range(1, 11))
    assert [s.return_1y for s in europe.stocks] == [n / 100 for n in range(12, 2, -1)]
    assert result["us"].passed == 0
    assert result["us"].stocks == []


@pytest.mark.parametrize(
    ("ticker", "changes", "passes"),
    [
        ("A.OL", {"market_cap": 20e9}, True),
        ("A.OL", {"market_cap": 19.99e9}, False),
        ("A", {"market_cap": 2.5e9}, True),
        ("A", {"market_cap": 2.49e9}, False),
        ("A.AS", {"market_cap": 2e9}, True),
        ("A.OL", {"average_volume_3m": 500_000.0}, True),
        ("A.OL", {"average_volume_3m": 499_999.0}, False),
        ("A", {"average_volume_3m": 62_500.0}, True),
        ("A", {"average_volume_3m": 62_499.0}, False),
    ],
)
def test_amounts_are_compared_in_eur(
    ticker: str, changes: dict[str, Any], passes: bool
) -> None:
    # @AC2
    market: MarketName = "europe" if "." in ticker else "us"
    stock = screened_stock(ticker, **changes)

    result = calculate_screen({market: [stock]}, THRESHOLDS, RATES, {})

    assert result[market].passed == int(passes)


def test_a_stock_shows_its_figures() -> None:
    # @AC2
    result = screen(us=[screened_stock("AAPL", return_1y=0.123456)])

    assert result["us"].stocks is not None
    (stock,) = result["us"].stocks
    assert stock.model_dump() == {
        "rank": 1,
        "ticker": "AAPL",
        "name": "AAPL name",
        "currency": "USD",
        "market_cap": 80_000_000_000,
        "daily_turnover": 80_000_000,
        "return_1y": 0.1235,
        "above_200d": 0.25,
        "debt": "within_limit",
        "other_listings": [],
        "open_call": None,
    }


def test_the_price_must_be_above_its_average() -> None:
    # @AC2
    level = screened_stock("A.AS", price=80.0)
    below = screened_stock("A.AS", price=72.0)
    off = THRESHOLDS.model_copy(update={"require_above_200_day_average": False})

    assert screen(europe=[level])["europe"].passed == 0
    (stock,) = screen(europe=[below], thresholds=off)["europe"].stocks or []
    assert stock.above_200d == -0.1


@pytest.mark.parametrize(
    "changes",
    [
        {"price": None},
        {"market_cap": None},
        {"average_volume_3m": None},
        {"average_200d": None},
        {"return_1y": None},
        {"currency": None},
        {"currency": "GBP"},
    ],
)
def test_a_missing_figure_doesnt_pass(changes: dict[str, Any]) -> None:
    result = screen(europe=[screened_stock("A.AS", **changes)])

    assert result["europe"].passed == 0


def test_a_bank_passes_without_being_judged_on_debt() -> None:
    # @AC3
    result = screen(europe=[screened_stock("INGA.AS", debt="not_judged")])

    (stock,) = result["europe"].stocks or []
    assert stock.debt == "not_judged"
    assert result["europe"].without_debt_figure == 0


@pytest.mark.parametrize(
    ("stocks", "passed", "without"),
    [
        ([screened_stock("A.AS", debt="unknown")], 0, 1),
        ([screened_stock("A.AS", debt="unknown", price=70.0)], 0, 0),
        ([screened_stock("A.AS", debt="over_limit")], 0, 0),
        (
            [
                screened_stock("A.AS", name="A", debt="unknown"),
                screened_stock("A", name="A"),
            ],
            1,
            0,
        ),
        (
            [
                screened_stock("A.AS", name="A", debt="unknown"),
                screened_stock("A", name="A", debt="over_limit"),
            ],
            0,
            0,
        ),
    ],
)
def test_a_company_without_a_debt_figure_is_left_out_and_counted(
    stocks: list[ScreenedStock], passed: int, without: int
) -> None:
    # @AC3
    europe = [s for s in stocks if "." in s.ticker]
    us = [s for s in stocks if "." not in s.ticker]

    result = screen(europe=europe, us=us)

    assert sum(m.passed or 0 for m in result.values()) == passed
    assert sum(m.without_debt_figure or 0 for m in result.values()) == without


@pytest.mark.parametrize(
    ("listings", "shown", "others"),
    [
        ([("ASML.AS", 100_000), ("ASML", 9_000_000)], "ASML.AS", ["ASML"]),
        (
            [("STMMI.MI", 900_000), ("STMPA.PA", 500_000), ("STM", 9_000_000)],
            "STMMI.MI",
            ["STM", "STMPA.PA"],
        ),
        ([("FRO", 9_000_000), ("FRO.OL", 1_000_000)], "FRO", ["FRO.OL"]),
    ],
)
def test_a_company_is_shown_once(
    listings: list[tuple[str, int]], shown: str, others: list[str]
) -> None:
    # @AC4
    stocks = [
        screened_stock(ticker, name="Company", average_volume_3m=float(volume))
        for ticker, volume in listings
    ]

    result = screen(
        europe=[s for s in stocks if "." in s.ticker],
        us=[s for s in stocks if "." not in s.ticker],
    )

    home: MarketName = "europe" if "." in shown else "us"
    away: MarketName = "us" if home == "europe" else "europe"
    (stock,) = result[home].stocks or []
    assert (stock.ticker, stock.other_listings) == (shown, others)
    assert result[away].passed == 0


def test_a_euro_listing_that_fails_doesnt_stand_for_the_company() -> None:
    # @AC4
    result = screen(
        europe=[screened_stock("CCEP.AS", name="CCEP", average_volume_3m=10_000.0)],
        us=[screened_stock("CCEP", name="CCEP")],
    )

    (stock,) = result["us"].stocks or []
    assert (stock.ticker, stock.other_listings) == ("CCEP", [])


def test_a_stock_without_a_full_name_stands_alone() -> None:
    result = screen(
        us=[
            screened_stock("NBIS", name=None, short_name="Nebius Group"),
            screened_stock("OTHER", name=None, return_1y=0.1),
        ]
    )

    assert result["us"].passed == 2
    assert [s.name for s in result["us"].stocks or []] == ["Nebius Group", "OTHER"]


def test_an_open_call_marks_its_stock_and_changes_nothing_else() -> None:
    # @AC5
    stocks = [
        screened_stock("A.AS", return_1y=0.3),
        screened_stock("B.AS", return_1y=0.2),
    ]

    before = screen(europe=stocks)["europe"].stocks
    marked = screen(europe=stocks, open_calls={"A.AS": 14})["europe"].stocks

    assert before is not None and marked is not None
    assert [s.open_call for s in before] == [None, None]
    assert [s.open_call for s in marked] == [14, None]
    assert [s.model_copy(update={"open_call": None}) for s in marked] == before


@pytest.mark.parametrize(
    ("open_calls", "expected"),
    [
        ({"A.PA": 7}, 7),
        ({"A.AS": 3, "A.PA": 7}, 7),
        ({"A.AS": 9, "A.PA": 7}, 9),
        ({"Z.AS": 1}, None),
    ],
)
def test_the_newest_open_call_over_all_passing_listings_counts(
    open_calls: dict[str, int], expected: int | None
) -> None:
    # @AC5
    stocks = [
        screened_stock("A.AS", name="A", average_volume_3m=2e6),
        screened_stock("A.PA", name="A"),
    ]

    listed = screen(europe=stocks, open_calls=open_calls)["europe"].stocks

    assert listed is not None
    (stock,) = listed
    assert (stock.ticker, stock.other_listings) == ("A.AS", ["A.PA"])
    assert stock.open_call == expected
