"""The estimate_value tool, in process on a fake provider."""

import json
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
    cash_flow_ttm,
    income_years,
    stock_candle,
)
from tests.test_get_fundamentals import (
    add_norwegian,
    as_it_is,
    fake_provider,
    reasons,
    unreachable,
    with_a_fund,
    with_candles_only,
)
from tests.test_server import (
    AFTER_CLOSE,
    AFTER_CLOSE_27,
    cache_for,
    journal_of,
    sessions,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def server_for(cache: StockCache) -> Any:
    return build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )


async def call(
    cache: StockCache,
    ticker: str = "ASML.AS",
    tool: str = "estimate_value",
    **arguments: float,
) -> Any:
    async with Client(server_for(cache)) as client:
        return await client.call_tool(tool, {"ticker": ticker} | arguments)


async def estimate(
    cache: StockCache, ticker: str = "ASML.AS", **arguments: float
) -> Any:
    result = await call(cache, ticker, **arguments)
    assert not result.is_error, result.content
    return result.structured_content


@pytest.mark.anyio
async def test_a_stock_with_its_estimate(tmp_path: Path) -> None:  # @AC1 @AC2
    cache = cache_for(fake_provider(), tmp_path)
    content = await estimate(cache, " asml.as ")
    own = (await call(cache, tool="get_fundamentals")).structured_content

    assert (content["ticker"], content["name"]) == ("ASML.AS", "ASML Holding N.V.")
    assert (content["kind"], content["currency"]) == ("other", "EUR")
    assert content["listing_currency"] == "EUR"
    assert (content["close"], content["based_on"]) == (102.0, "2026-10-29")
    assert content["market_value"] == own["valuation"]["market_value"]
    assert content["assumptions"] == {
        "discount_rate": 0.09,
        "long_term_growth": 0.025,
        "growth": None,
        "growth_years": 5,
        "fade_years": 5,
    }
    growth = content["assumed_growth"]
    assert list(growth["starts"]) == ["latest", "average_3y"]
    found = [r["growth"] for s in growth["starts"].values() for r in s["rates"]]
    assert len(found) == 6
    assert (growth["low"], growth["high"]) == (min(found), max(found))
    assert content["achieved"] == {
        name: own["growth"][name] for name in ("revenue_1y", "revenue_3y")
    }
    assert content["value_per_share"] is None
    assert content["sources"] == own["sources"]
    assert content["missing"] == []
    assert (content["is_current"], content["warning"]) == (True, None)


@pytest.mark.anyio
async def test_changed_assumptions_are_used_and_returned(tmp_path: Path) -> None:
    # @AC3
    cache = cache_for(fake_provider(), tmp_path)
    content = await estimate(cache, discount_rate=0.12, long_term_growth=0.01)

    assert content["assumptions"]["discount_rate"] == 0.12
    assert content["assumptions"]["long_term_growth"] == 0.01
    rates = content["assumed_growth"]["starts"]["latest"]["rates"]
    assert [r["discount_rate"] for r in rates] == [0.11, 0.12, 0.13]
    default = await estimate(cache)
    assert content["assumed_growth"]["low"] > default["assumed_growth"]["low"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"discount_rate": 0.25}, "discount_rate must be from 0.05 to 0.2"),
        ({"long_term_growth": 0.05}, "long_term_growth must be from 0.0 to 0.04"),
        (
            {"discount_rate": 0.05, "long_term_growth": 0.04},
            "at least 0.02 below the discount_rate (0.05)",
        ),
        ({"growth": 1.5}, "growth must be from -0.5 to 1.0"),
    ],
)
async def test_an_assumption_outside_its_range_is_refused(
    tmp_path: Path, arguments: dict[str, float], message: str
) -> None:  # @AC3
    fake = fake_provider()
    result = await call(cache_for(fake, tmp_path), **arguments)

    assert result.is_error
    assert message in result.content[0].text
    assert fake.history_calls == []


@pytest.mark.anyio
async def test_the_value_per_share_is_in_the_listing_currency(tmp_path: Path) -> None:
    # @AC4
    fake = fake_provider()
    add_norwegian(fake)
    cache = cache_for(fake, tmp_path)
    assumed = (await estimate(cache, "EQNR.OL"))["assumed_growth"]
    growth = assumed["starts"]["latest"]["rates"][1]["growth"]

    content = await estimate(cache, "EQNR.OL", growth=growth)

    assert (content["currency"], content["listing_currency"]) == ("USD", "NOK")
    (_, middle, _) = content["value_per_share"]["starts"]["latest"]["rates"]
    # At the growth the price assumes, a share is worth its price: 100 NOK.
    assert middle["value"] == pytest.approx(100.0, rel=1e-3)
    assert content["assumptions"]["growth"] == growth


@pytest.mark.anyio
async def test_a_bank_gets_no_estimate_and_no_error(tmp_path: Path) -> None:  # @AC6
    fake = fake_provider(industry="banks-regional")
    content = await estimate(cache_for(fake, tmp_path))

    assert (content["kind"], content["assumed_growth"]) == ("bank", None)
    assert reasons(content) == {
        "assumed_growth": "not meaningful for a bank or insurer"
    }


@pytest.mark.anyio
async def test_without_a_rate_there_is_no_estimate(tmp_path: Path) -> None:  # @AC6
    fake = fake_provider()
    add_norwegian(fake)
    fake.unreachable.add("EURUSD=X")
    content = await estimate(cache_for(fake, tmp_path), "EQNR.OL")

    assert (content["market_value"], content["assumed_growth"]) == (None, None)
    reason = "no exchange rate from NOK to USD"
    assert reasons(content) == {"market_value": reason, "assumed_growth": reason}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("ticker", "set_up"),
    [
        ("NOPE", as_it_is),
        ("VOD.L", as_it_is),
        ("SPY", with_a_fund),
        ("ASML.AS", unreachable),
        ("ASML.AS", with_candles_only),
    ],
)
async def test_what_get_fundamentals_refuses_is_refused(
    tmp_path: Path, ticker: str, set_up: Any
) -> None:  # @AC6
    fake = fake_provider()
    cache = cache_for(fake, tmp_path)
    set_up(fake, cache)

    result = await call(cache, ticker)
    other = await call(cache, ticker, "get_fundamentals")

    assert result.is_error
    assert result.content[0].text == other.content[0].text.replace(
        "get_fundamentals", "estimate_value"
    )


@pytest.mark.anyio
async def test_an_exchange_rate_is_refused(tmp_path: Path) -> None:  # @AC6
    result = await call(cache_for(fake_provider(), tmp_path), "EURUSD=X")

    assert result.is_error
    assert "is an exchange rate" in result.content[0].text


@pytest.mark.anyio
async def test_stale_figures_are_marked(tmp_path: Path) -> None:  # @AC6
    fake = fake_provider()
    fake.now = AFTER_CLOSE_27
    cache = cache_for(fake, tmp_path)
    await estimate(cache)
    fake.now = AFTER_CLOSE
    fake.reachable = False

    content = await estimate(cache)

    assert content["is_current"] is False
    assert "figures couldn't be updated" in content["warning"]
    assert content["assumed_growth"]["low"] is not None


@pytest.mark.anyio
async def test_the_longest_answer_stays_short(tmp_path: Path) -> None:
    fake = fake_provider()
    add_norwegian(
        fake,
        sector="real_estate",
        total_debt=900_000 * MILLION,
        market_value=6_400_000 * MILLION,
        income_years=income_years(revenue=[None] * 4),
        cash_flow_ttm=cash_flow_ttm(free=6000),
        income_ttm=None,
    )
    fake.listings["EQNR.OL"] = Listing("EQNR.OL", "E" * 60, "NOK", "XOSL")
    for pair, rate in (("EURNOK=X", 10.0), ("EURUSD=X", 1.25)):
        fx = [stock_candle(day, rate) for day in sessions("24/5", 5)]
        fake.histories[pair] = History(fx, [], [])
    fake.now = AFTER_CLOSE_27
    cache = cache_for(fake, tmp_path)
    await estimate(cache, "EQNR.OL", growth=0.1)
    fake.now = AFTER_CLOSE
    fake.reachable = False

    content = await estimate(cache, "EQNR.OL", growth=0.1)

    assert content["warning"] and content["note"] and content["missing"]
    assert None not in (content["assumed_growth"], content["value_per_share"])
    assert len(json.dumps(content)) < 4000


@pytest.mark.anyio
async def test_the_description_isnt_a_verdict(tmp_path: Path) -> None:
    async with Client(server_for(cache_for(fake_provider(), tmp_path))) as client:
        tools = (await client.list_tools()).tools
    tool = next(t for t in tools if t.name == "estimate_value")

    assert tool.annotations is not None
    assert tool.annotations.read_only_hint and tool.annotations.open_world_hint
    description = " ".join((tool.description or "").split())
    assert "depends on the assumptions" in description
    assert "a high or low assumed growth isn't a verdict" in description
    assert "when margins change" in description
    sentence = server_module.INSTRUCTIONS.split("estimate_value returns")[1]
    assert "it's context, neither for nor against a call" in sentence.split(". ")[0]
