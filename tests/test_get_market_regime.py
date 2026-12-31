from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from fartt.data import History, Listing
from fartt.market_config import Indices, MarketConfig, RegimeConfig
from fartt.server import build_server
from fartt.server import server as server_module
from fartt.stock_cache import StockCache
from tests.fakes import (
    MARKET_CONFIG,
    RISK_CONFIG,
    SCREEN_CONFIG,
    FakeProvider,
    stock_candle,
)
from tests.test_server import (
    AAPL,
    AFTER_CLOSE,
    AFTER_CLOSE_27,
    ASML,
    cache_for,
    journal_of,
    sessions,
)

SPY = Listing("SPY", "SPDR S&P 500 ETF Trust", "USD", "XNYS")
IMEU = Listing("IMEU.AS", "iShares Core MSCI Europe UCITS ETF", "EUR", "XAMS")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def closing(exchange: str, closes: list[float]) -> History:
    """A history of `closes` on the exchange's sessions up to 2026-10-29."""
    days = sessions(exchange, len(closes))
    return History(
        [stock_candle(day, close) for day, close in zip(days, closes, strict=True)],
        [],
        [],
    )


RISING = [100 + 0.05 * i for i in range(300)]
FALLING = [200 - 0.05 * i for i in range(300)]


def provider(now: datetime = AFTER_CLOSE) -> FakeProvider:
    return FakeProvider(
        histories={
            "SPY": closing("XNYS", RISING),
            "IMEU.AS": closing("XAMS", FALLING),
        },
        listings={"SPY": SPY, "IMEU.AS": IMEU},
        now=now,
    )


async def call(
    cache: StockCache,
    tool: str = "get_market_regime",
    arguments: dict[str, Any] | None = None,
    config: MarketConfig = MARKET_CONFIG,
) -> Any:
    server = build_server(cache, journal_of(cache), RISK_CONFIG, config, SCREEN_CONFIG)
    async with Client(server) as client:
        return await client.call_tool(tool, arguments or {})


async def regime(cache: StockCache, config: MarketConfig = MARKET_CONFIG) -> Any:
    result = await call(cache, config=config)
    assert not result.is_error, result.content
    return result.structured_content


def assert_unserved(market: dict[str, Any], ticker: str) -> None:
    """A market with nothing but its ticker and the reason."""
    assert market["ticker"] == ticker
    assert market["is_current"] is False
    assert market["note"]
    for field, value in market.items():
        if field not in ("ticker", "is_current", "note"):
            assert value is None, field


@pytest.mark.anyio
async def test_both_markets_are_returned_in_full(tmp_path: Path) -> None:
    # @AC1
    cache = cache_for(provider(), tmp_path)

    content = await regime(cache)

    assert content["high_volatility"] == 0.25
    for key, listing, state, close in [
        ("us", SPY, "risk_on", RISING[-1]),
        ("europe", IMEU, "risk_off", FALLING[-1]),
    ]:
        market = content[key]
        assert market["state"] == state
        assert (market["ticker"], market["name"], market["currency"]) == (
            listing.ticker,
            listing.name,
            listing.currency,
        )
        assert market["based_on"] == "2026-10-29"
        assert market["close"] == round(close, 4)
        assert market["volatility"]["high"] is False
        assert market["is_current"] is True
        assert (market["warning"], market["note"]) == (None, None)
        indicators = await call(cache, "get_indicators", {"ticker": listing.ticker})
        assert market["sma_200"] == indicators.structured_content["sma_200"]
        assert set(market["sma_200"]) == {
            "value",
            "price_vs",
            "distance",
            "slope",
            "days",
        }


@pytest.mark.anyio
async def test_a_stale_index_keeps_its_state(tmp_path: Path) -> None:
    # @AC4
    fake = provider(now=AFTER_CLOSE_27)
    cache = cache_for(fake, tmp_path)
    await regime(cache)
    fake.now = AFTER_CLOSE
    fake.unreachable = {"SPY"}

    content = await regime(cache)

    us = content["us"]
    assert (us["state"], us["based_on"]) == ("risk_on", "2026-10-27")
    assert us["is_current"] is False
    assert "2 sessions behind" in us["warning"]
    assert content["europe"]["is_current"] is True


@pytest.mark.anyio
async def test_a_short_history_has_no_state(tmp_path: Path) -> None:
    # @AC5
    fake = provider()
    fake.histories["IMEU.AS"] = closing("XAMS", FALLING[-30:])

    content = await regime(cache_for(fake, tmp_path))

    europe = content["europe"]
    assert (europe["state"], europe["sma_200"]) == (None, None)
    assert europe["close"] is not None
    assert europe["volatility"] is not None
    assert "205 sessions" in europe["note"]
    assert "30 are cached" in europe["note"]
    assert content["us"]["state"] == "risk_on"
    assert (europe["since"], europe["previous_state"]) == (None, None)


@pytest.mark.anyio
async def test_each_market_says_since_when_and_what_it_was(tmp_path: Path) -> None:
    # @AC6
    fake = provider()
    fake.histories["SPY"] = closing("XNYS", [*RISING[:-1], 108.0])

    content = await regime(cache_for(fake, tmp_path))

    us, europe = content["us"], content["europe"]
    assert (us["state"], us["since"], us["previous_state"]) == (
        "caution",
        "2026-10-29",
        "risk_on",
    )
    assert us["since"] == us["based_on"]
    assert europe["since"] == sessions("XAMS", 300)[204].isoformat()
    assert europe["previous_state"] is None


@pytest.mark.anyio
async def test_a_stale_index_dates_its_state_up_to_its_last_session(
    tmp_path: Path,
) -> None:
    # @AC6
    fake = provider(now=AFTER_CLOSE_27)
    fake.histories["SPY"] = closing("XNYS", [*RISING[:-3], 108.0, 108.0, 108.0])
    cache = cache_for(fake, tmp_path)
    await regime(cache)
    fake.now = AFTER_CLOSE
    fake.unreachable = {"SPY"}

    us = (await regime(cache))["us"]

    assert us["is_current"] is False
    assert (us["since"], us["based_on"]) == ("2026-10-27", "2026-10-27")
    assert us["previous_state"] == "risk_on"


def not_listed(fake: FakeProvider) -> None:
    del fake.listings["IMEU.AS"]


def no_history(fake: FakeProvider) -> None:
    fake.histories["IMEU.AS"] = History([], [], [])


def unreachable(fake: FakeProvider) -> None:
    fake.unreachable = {"IMEU.AS"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("break_index", "reason"),
    [
        (not_listed, "doesn't know IMEU.AS"),
        (no_history, "no closed sessions"),
        (unreachable, "Nothing is cached for IMEU.AS"),
    ],
)
async def test_one_index_that_cant_be_served_leaves_the_other(
    tmp_path: Path, break_index: Any, reason: str
) -> None:
    # @AC6
    fake = provider()
    break_index(fake)

    content = await regime(cache_for(fake, tmp_path))

    assert_unserved(content["europe"], "IMEU.AS")
    assert reason in content["europe"]["note"]
    assert content["us"]["state"] == "risk_on"
    assert content["us"]["is_current"] is True


@pytest.mark.anyio
async def test_neither_index_served_is_not_an_error(tmp_path: Path) -> None:
    # @AC6
    fake = provider()
    fake.reachable = False

    content = await regime(cache_for(fake, tmp_path))

    assert_unserved(content["us"], "SPY")
    assert_unserved(content["europe"], "IMEU.AS")


@pytest.mark.anyio
async def test_an_index_yahoo_dropped_keeps_its_name(tmp_path: Path) -> None:
    fake = provider(now=AFTER_CLOSE_27)
    cache = cache_for(fake, tmp_path)
    await regime(cache)
    fake.now = AFTER_CLOSE
    del fake.listings["SPY"]

    us = (await regime(cache))["us"]

    assert (us["name"], us["currency"]) == (SPY.name, "USD")
    for field in ("state", "based_on", "close", "sma_200"):
        assert us[field] is None, field
    assert "doesn't know SPY" in us["note"]


@pytest.mark.anyio
async def test_a_cache_it_cant_read_is_a_tool_error(tmp_path: Path) -> None:
    (tmp_path / "stocks").mkdir()
    (tmp_path / "stocks" / "SPY").write_text("not a folder")

    result = await call(cache_for(provider(), tmp_path))

    assert result.is_error
    assert "SPY" in result.content[0].text
    assert "operator" in result.content[0].text


@pytest.mark.anyio
async def test_the_config_decides_indices_and_threshold(tmp_path: Path) -> None:
    # @AC7
    fake = FakeProvider(
        histories={
            "AAPL": closing("XNYS", RISING),
            "ASML.AS": closing("XAMS", RISING),
        },
        listings={"AAPL": AAPL, "ASML.AS": ASML},
        now=AFTER_CLOSE,
    )
    config = MarketConfig(
        source=tmp_path / "market.toml",
        regime=RegimeConfig(
            high_volatility=0.4, indices=Indices(us="AAPL", europe="ASML.AS")
        ),
        sectors=MARKET_CONFIG.sectors,
    )

    content = await regime(cache_for(fake, tmp_path), config)

    assert content["high_volatility"] == 0.4
    assert content["us"]["ticker"] == "AAPL"
    assert content["europe"]["ticker"] == "ASML.AS"


@pytest.mark.anyio
async def test_it_is_read_only_without_arguments(tmp_path: Path) -> None:
    cache = cache_for(provider(), tmp_path)
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )
    async with Client(server) as client:
        tools = (await client.list_tools()).tools

    tool = next(t for t in tools if t.name == "get_market_regime")
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.open_world_hint is True
    assert tool.input_schema.get("properties", {}) == {}
    assert tool.description is not None
    assert "forecast" in tool.description


def test_the_instructions_mention_get_market_regime() -> None:
    assert "get_market_regime" in server_module.INSTRUCTIONS
