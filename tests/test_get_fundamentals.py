"""The get_fundamentals tool, in process on a fake provider."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from fartt.data import History, Listing
from fartt.server import build_server
from fartt.server import server as server_module
from fartt.stock_cache import StockCache
from tests.fakes import (
    MARKET_CONFIG,
    MILLION,
    RISK_CONFIG,
    SCREEN_CONFIG,
    FakeProvider,
    balance_sheet,
    income_ttm,
    income_years,
    stock_candle,
    stock_fundamentals,
)
from tests.test_server import (
    AFTER_CLOSE,
    AFTER_CLOSE_27,
    cache_for,
    journal_of,
    provider,
    sessions,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def flat(exchange: str, close: float) -> History:
    days = sessions(exchange, 3)
    return History([stock_candle(day, close) for day in days], [], [])


def fake_provider(**changes: Any) -> FakeProvider:
    fake = provider(sessions("XAMS", 3))
    fake.statements["ASML.AS"] = stock_fundamentals(**changes)
    return fake


def add_norwegian(fake: FakeProvider, **changes: Any) -> None:
    fake.histories["EQNR.OL"] = flat("XOSL", 100.0)
    fake.listings["EQNR.OL"] = Listing("EQNR.OL", "Equinor ASA", "NOK", "XOSL")
    for pair, currency, rate in [("EURNOK=X", "NOK", 10.0), ("EURUSD=X", "USD", 1.25)]:
        fake.histories[pair] = flat("24/5", rate)
        fake.listings[pair] = Listing(pair, pair, currency, "24/5")
    fake.statements["EQNR.OL"] = stock_fundamentals(currency="USD", **changes)


async def call(cache: StockCache, ticker: str = "ASML.AS") -> Any:
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )
    async with Client(server) as client:
        return await client.call_tool("get_fundamentals", {"ticker": ticker})


async def fundamentals(cache: StockCache, ticker: str = "ASML.AS") -> Any:
    result = await call(cache, ticker)
    assert not result.is_error, result.content
    return result.structured_content


def reasons(content: Any) -> dict[str, str]:
    return {m["field"]: m["reason"] for m in content["missing"]}


@pytest.mark.anyio
async def test_a_stock_with_its_figures_and_sources(tmp_path: Path) -> None:
    # @AC1 @AC4
    content = await fundamentals(cache_for(fake_provider(), tmp_path), " asml.as ")

    assert (content["ticker"], content["name"]) == ("ASML.AS", "ASML Holding N.V.")
    assert (content["sector"], content["industry"]) == ("technology", "semiconductors")
    assert content["kind"] == "other"
    assert (content["currency"], content["listing_currency"]) == ("EUR", "EUR")
    assert len(content["years"]) == 4
    assert content["current"]["revenue"] == 1600 * MILLION
    assert content["valuation"]["market_value"] == 6528 * MILLION
    assert content["valuation"]["pe"] == 20.4
    assert content["sources"] == {
        "provider": "Yahoo Finance",
        "fetched_at": "2026-10-29T21:00:00Z",
        "income": {"basis": "ttm", "ends": "2026-09-30"},
        "cash_flow": {"basis": "ttm", "ends": "2026-09-30"},
        "balance_sheet": "2026-09-30",
        "debt_and_cash": "Yahoo's summary, which gives no date for them",
        "based_on": "2026-10-29",
        "rate_session": None,
    }
    assert content["is_current"] is True
    assert (content["warning"], content["note"]) == (None, None)
    assert (content["signs"], content["missing"]) == ([], [])


@pytest.mark.anyio
async def test_an_oslo_stock_reporting_in_dollars(tmp_path: Path) -> None:  # @AC2
    fake = fake_provider()
    add_norwegian(fake)

    content = await fundamentals(cache_for(fake, tmp_path), "EQNR.OL")

    assert (content["currency"], content["listing_currency"]) == ("USD", "NOK")
    assert content["debt"]["total_debt"] == 250 * MILLION
    assert content["valuation"]["market_value"] == 800 * MILLION
    assert content["sources"]["rate_session"] == "2026-10-28"
    assert "2026-10-28" in content["warning"]
    assert content["is_current"] is True

    fake.unreachable.add("EURUSD=X")
    content = await fundamentals(cache_for(fake, tmp_path / "other"), "EQNR.OL")

    assert content["valuation"]["pe"] is None
    assert reasons(content)["valuation.pe"] == "no exchange rate from NOK to USD"


@pytest.mark.anyio
async def test_a_banks_figures(tmp_path: Path) -> None:  # @AC3
    fake = fake_provider(industry="banks-regional")

    content = await fundamentals(cache_for(fake, tmp_path))

    assert content["kind"] == "bank"
    assert content["valuation"]["pe"] is not None
    assert content["valuation"]["enterprise_value"] is None
    assert "valuation.enterprise_value" in reasons(content)


@pytest.mark.anyio
async def test_signs_are_listed(tmp_path: Path) -> None:  # @AC5
    fake = fake_provider(income_ttm=income_ttm(net_income=-1))

    content = await fundamentals(cache_for(fake, tmp_path))

    assert [s["sign"] for s in content["signs"]] == ["loss"]


@pytest.mark.anyio
async def test_a_second_call_in_the_session_doesnt_ask_again(
    tmp_path: Path,
) -> None:  # @AC6
    fake = fake_provider()
    fake.now = AFTER_CLOSE_27
    cache = cache_for(fake, tmp_path)

    await fundamentals(cache)
    await fundamentals(cache)

    assert fake.fundamentals_calls == ["ASML.AS"]
    fake.now = AFTER_CLOSE
    await fundamentals(cache)
    assert fake.fundamentals_calls == ["ASML.AS", "ASML.AS"]


@pytest.mark.anyio
async def test_an_unreachable_provider_serves_the_cached_figures(
    tmp_path: Path,
) -> None:  # @AC6
    fake = fake_provider()
    fake.now = AFTER_CLOSE_27
    cache = cache_for(fake, tmp_path)
    await fundamentals(cache)
    fake.now = AFTER_CLOSE
    fake.reachable = False

    content = await fundamentals(cache)

    assert content["is_current"] is False
    assert "figures couldn't be updated" in content["warning"]
    assert "2026-10-27, 2 days ago" in content["warning"]
    assert content["sources"]["fetched_at"] == "2026-10-27T21:00:00Z"


@pytest.mark.anyio
async def test_statements_that_vanish_leave_the_cached_ones(tmp_path: Path) -> None:
    fake = fake_provider()
    fake.now = AFTER_CLOSE_27
    cache = cache_for(fake, tmp_path)
    await fundamentals(cache)
    fake.now = AFTER_CLOSE
    del fake.statements["ASML.AS"]

    content = await fundamentals(cache)

    assert content["is_current"] is False
    assert "Yahoo gave no financial statements this time" in content["warning"]
    assert "2 days" in content["warning"]
    assert content["current"]["revenue"] == 1600 * MILLION


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("ends", "warned"), [(date(2025, 12, 28), False), (date(2025, 12, 27), True)]
)
async def test_old_income_figures_give_a_warning(
    tmp_path: Path, ends: date, warned: bool
) -> None:  # @AC7
    years = income_years()
    fake = fake_provider(
        income_ttm=None,
        income_years=(*years[:-1], years[-1].model_copy(update={"ends": ends})),
    )

    content = await fundamentals(cache_for(fake, tmp_path))

    if warned:
        assert "2025-12-27, 306 days ago" in content["warning"]
    else:
        assert content["warning"] is None
    assert content["is_current"] is True


@pytest.mark.anyio
async def test_a_debt_that_doesnt_match_gives_a_note(tmp_path: Path) -> None:  # @AC7
    fake = fake_provider(total_debt=481 * MILLION)

    content = await fundamentals(cache_for(fake, tmp_path))

    assert "481.0m" in content["note"]
    assert "240.0m" in content["note"]


def with_candles_only(fake: FakeProvider, cache: StockCache) -> None:
    cache.update("ASML.AS")
    fake.reachable = False


def unreachable(fake: FakeProvider, cache: StockCache) -> None:
    fake.reachable = False


def with_a_fund(fake: FakeProvider, cache: StockCache) -> None:
    fake.histories["SPY"] = flat("XNYS", 500.0)
    fake.listings["SPY"] = Listing("SPY", "SPDR S&P 500", "USD", "XNYS")


def as_it_is(fake: FakeProvider, cache: StockCache) -> None:
    pass


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("ticker", "set_up", "phrases"),
    [
        ("NOPE", as_it_is, ["Check the ticker"]),
        ("VOD.L", as_it_is, ["outside the universe"]),
        ("EURUSD=X", as_it_is, ["is an exchange rate"]),
        ("SPY", with_a_fund, ["no financial statements", "company"]),
        ("ASML.AS", unreachable, ["Try again later"]),
        (
            "ASML.AS",
            with_candles_only,
            ["No fundamentals are cached for ASML.AS", "Try again later"],
        ),
    ],
)
async def test_what_cant_be_served_says_why_and_what_to_do(
    tmp_path: Path, ticker: str, set_up: Any, phrases: list[str]
) -> None:  # @AC8
    fake = fake_provider()
    cache = cache_for(fake, tmp_path)
    set_up(fake, cache)

    result = await call(cache, ticker)

    assert result.is_error
    for phrase in phrases:
        assert phrase in result.content[0].text


@pytest.mark.anyio
async def test_a_damaged_file_is_for_the_operator(tmp_path: Path) -> None:
    cache = cache_for(fake_provider(), tmp_path)
    cache.update("ASML.AS")
    (cache.directory("ASML.AS") / "fundamentals.json").write_text("garbage")

    result = await call(cache)

    assert result.is_error
    assert "ASML.AS" in result.content[0].text
    assert "operator" in result.content[0].text


def falling_to_a_loss(gaps: bool) -> dict[str, Any]:
    """The most that can be missing and signalled at once."""
    none: list[float | None] = [None] * 4
    nets: list[float | None] = [400, 300, 200, -100]
    other: list[float | None] = [None, 300, None, 390] if gaps else none
    names = ("revenue", "gross_profit", "operating_income", "ebit", "ebitda")
    return {
        "income_years": income_years(
            net_income=nets, interest_expense=other, **dict.fromkeys(names, other)
        ),
        "income_ttm": None,
        "cash_flow_ttm": None,
        "cash_flow_years": (),
        "quarterly_balance_sheets": (balance_sheet(equity=-1),),
        "total_debt": 9_000_000 * MILLION,
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("ticker", "changes"),
    [
        ("ASML.AS", {}),
        ("EQNR.OL", falling_to_a_loss(False) | {"industry": "banks-diversified"}),
        (
            "EQNR.OL",
            falling_to_a_loss(True)
            | {"industry": "utilities-diversified", "sector": "utilities"},
        ),
    ],
)
async def test_the_answer_stays_within_6000_characters(
    tmp_path: Path, ticker: str, changes: dict[str, Any]
) -> None:
    fake = fake_provider()
    add_norwegian(fake, **changes)
    fake.unreachable.add("EURUSD=X")

    content = await fundamentals(cache_for(fake, tmp_path), ticker)

    assert len(json.dumps(content)) < 6000


@pytest.mark.anyio
async def test_the_description_says_signs_arent_a_verdict(
    tmp_path: Path,
) -> None:  # @AC5
    cache = cache_for(fake_provider(), tmp_path)
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )
    async with Client(server) as client:
        tools = (await client.list_tools()).tools
    tool = next(t for t in tools if t.name == "get_fundamentals")

    assert tool.annotations is not None
    assert tool.annotations.read_only_hint and tool.annotations.open_world_hint
    description = " ".join((tool.description or "").split())
    assert "aren't a verdict" in description
    assert "doesn't mean the stock is sound" in description
    sentence = server_module.INSTRUCTIONS.split("get_fundamentals returns")[1]
    assert "evidence, not a verdict" in sentence.split(". ")[0]
