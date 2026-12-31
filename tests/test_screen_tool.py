import json
from datetime import date, timedelta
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
    RISK_CONFIG,
    SCREEN_CONFIG,
    FakeProvider,
    decision_draft,
    decision_score,
    screened_stock,
    stock_candle,
)
from tests.test_server import AFTER_CLOSE, cache_for, journal_of, seed, sessions


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def provider() -> FakeProvider:
    """The two exchange rates, and a stock or two for each market."""
    histories: dict[str, History] = {}
    listings: dict[str, Listing] = {}
    for pair, currency, rate in [("EURUSD=X", "USD", 1.25), ("EURNOK=X", "NOK", 10.0)]:
        days = sessions("24/5", 5)
        histories[pair] = History([stock_candle(day, rate) for day in days], [], [])
        listings[pair] = Listing(pair, f"EUR/{currency}", currency, "24/5")
    fake = FakeProvider(histories, listings, now=AFTER_CLOSE)
    fake.screens = {
        "us": [screened_stock("AAPL")],
        "europe": [
            screened_stock("ASML.AS", return_1y=0.4),
            screened_stock("EQNR.OL", return_1y=0.3),
        ],
    }
    return fake


async def call(cache: StockCache, **arguments: str) -> Any:
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )
    async with Client(server) as client:
        return await client.call_tool("screen", arguments)


async def screen(cache: StockCache, **arguments: str) -> Any:
    result = await call(cache, **arguments)
    assert not result.is_error, result.content
    return result.structured_content


def tickers(content: Any, market: str) -> list[str]:
    return [stock["ticker"] for stock in content["markets"][market]["stocks"]]


@pytest.mark.anyio
async def test_both_markets_are_screened(tmp_path: Path) -> None:
    # @AC1 @AC2
    fake = provider()

    content = await screen(cache_for(fake, tmp_path))

    assert list(content["markets"]) == ["us", "europe"]
    assert tickers(content, "us") == ["AAPL"]
    assert tickers(content, "europe") == ["ASML.AS", "EQNR.OL"]
    assert content["thresholds"] == {
        "min_market_cap": 2_000_000_000,
        "min_daily_turnover": 5_000_000,
        "require_profit": True,
        "max_net_debt_to_ebitda": 4,
        "require_above_200_day_average": True,
    }
    assert content["source"] == "Yahoo Finance"
    assert content["fetched_at"] == "2026-10-29T21:00:00Z"
    assert (content["warning"], content["note"]) == (None, None)


@pytest.mark.anyio
async def test_yahoo_filters_on_the_thresholds_in_each_currency(
    tmp_path: Path,
) -> None:
    # @AC2
    fake = provider()

    await screen(cache_for(fake, tmp_path))

    assert [market for market, _ in fake.screen_calls] == ["us", "europe"]
    for _, filters in fake.screen_calls:
        assert filters.min_market_cap == {"EUR": 2e9, "USD": 2.5e9, "NOK": 20e9}
        assert filters.require_profit is True
        assert filters.max_net_debt_to_ebitda == 4
        assert filters.sector is None


@pytest.mark.anyio
async def test_one_market_still_compares_both(tmp_path: Path) -> None:
    # @AC4 @AC5
    fake = provider()
    fake.screens = {
        "us": [screened_stock("FRO", name="Frontline", average_volume_3m=9e6)],
        "europe": [
            screened_stock("FRO.OL", name="Frontline"),
            screened_stock("ASML.AS"),
        ],
    }

    content = await screen(cache_for(fake, tmp_path), market="europe")

    assert list(content["markets"]) == ["europe"]
    assert tickers(content, "europe") == ["ASML.AS"]
    assert [market for market, _ in fake.screen_calls] == ["us", "europe"]


@pytest.mark.anyio
async def test_a_sector_is_passed_on(tmp_path: Path) -> None:
    # @AC5
    fake = provider()

    await screen(cache_for(fake, tmp_path), sector="energy")

    assert [filters.sector for _, filters in fake.screen_calls] == ["energy"] * 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("arguments", "accepted"),
    [({"market": "asia"}, ["'us'", "'europe'"]), ({"sector": "tech"}, ["technology"])],
)
async def test_an_unknown_market_or_sector_is_refused(
    tmp_path: Path, arguments: dict[str, str], accepted: list[str]
) -> None:
    # @AC5
    fake = provider()

    result = await call(cache_for(fake, tmp_path), **arguments)

    assert result.is_error
    for value in accepted:
        assert value in result.content[0].text
    assert fake.screen_calls == []
    assert fake.history_calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("market", [None, "us"])
async def test_a_missing_market_is_named(tmp_path: Path, market: str | None) -> None:
    # @AC7
    fake = provider()
    fake.unscreenable = {"europe"}
    arguments = {} if market is None else {"market": market}

    content = await screen(cache_for(fake, tmp_path), **arguments)

    assert tickers(content, "us") == ["AAPL"]
    if market is None:
        assert content["markets"]["europe"] == {
            "passed": None,
            "without_debt_figure": None,
            "stocks": None,
        }
    else:
        assert list(content["markets"]) == ["us"]
    assert content["warning"] == (
        "The European market couldn't be screened: Fake provider is unreachable. "
        "Try again later. Its listings weren't compared with the US ones, so a "
        "company listed in both can show another listing than usual."
    )


@pytest.mark.anyio
async def test_a_missing_rate_stops_only_its_market(tmp_path: Path) -> None:
    # @AC7
    fake = provider()
    fake.unreachable = {"EURNOK=X"}

    content = await screen(cache_for(fake, tmp_path))

    assert content["markets"]["europe"]["stocks"] is None
    assert "no EUR/NOK rate is cached" in content["warning"]
    assert "unreachable" in content["warning"]
    assert tickers(content, "us") == ["AAPL"]


@pytest.mark.anyio
@pytest.mark.parametrize("broken", ["rates", "screener"])
async def test_neither_market_is_an_error(tmp_path: Path, broken: str) -> None:
    # @AC7
    fake = provider()
    if broken == "rates":
        fake.reachable = False
    else:
        fake.unscreenable = {"us", "europe"}

    result = await call(cache_for(fake, tmp_path))

    assert result.is_error
    text = result.content[0].text
    assert "Neither market could be screened." in text
    assert "unreachable" in text
    assert "US market" in text and "European market" in text


@pytest.mark.anyio
async def test_an_old_rate_is_warned_about(tmp_path: Path) -> None:
    # @AC7
    fake = provider()
    cache = cache_for(fake, tmp_path)
    before = await screen(cache)
    fake.now += timedelta(days=1)
    fake.unreachable = {"EURUSD=X", "EURNOK=X"}

    content = await screen(cache)

    assert content["markets"] == before["markets"]
    assert content["warning"] == (
        "The EUR/USD rate is from 2026-10-28, not from 2026-10-29, the newest "
        "closed session. The EUR/NOK rate is from 2026-10-28, not from "
        "2026-10-29, the newest closed session."
    )


@pytest.mark.anyio
async def test_nothing_passed_says_so(tmp_path: Path) -> None:
    # @AC8
    fake = provider()
    fake.screens["us"] = []

    content = await screen(cache_for(fake, tmp_path))

    assert content["markets"]["us"]["stocks"] == []
    assert content["note"] == "Nothing passed in the US market."


@pytest.mark.anyio
async def test_more_than_ten_says_how_many(tmp_path: Path) -> None:
    # @AC8
    fake = provider()
    fake.screens["us"] = [screened_stock(f"T{n}") for n in range(12)]

    content = await screen(cache_for(fake, tmp_path))

    assert content["note"] == (
        "12 companies passed in the US market; the 10 with the highest one-year "
        "return are listed, so 2 more passed. A sector narrows the list."
    )


@pytest.mark.anyio
async def test_the_answer_stays_small(tmp_path: Path) -> None:
    fake = provider()
    fake.screens = {
        "us": [
            screened_stock(f"US{letter}{n}", name=f"US company {n:02d} ".ljust(60, "x"))
            for n in range(15)
            for letter in "ABC"
        ],
        "europe": [
            screened_stock(
                f"EU{n}.{suffix}", name=f"EU company {n:02d} ".ljust(60, "x")
            )
            for n in range(15)
            for suffix in ("AS", "PA", "MI")
        ],
    }
    cache = cache_for(fake, tmp_path)
    seed(cache, decision_draft(ticker="EU0.AS"))
    await screen(cache)
    fake.now += timedelta(days=1)
    fake.unreachable = {"EURUSD=X", "EURNOK=X"}

    content = await screen(cache)

    assert content["warning"] is not None
    assert len(content["markets"]["us"]["stocks"]) == 10
    assert len(json.dumps(content)) < 8_000


@pytest.mark.anyio
async def test_the_description_says_its_no_advice(tmp_path: Path) -> None:
    cache = cache_for(provider(), tmp_path)
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )
    async with Client(server) as client:
        tools = (await client.list_tools()).tools

    (tool,) = [t for t in tools if t.name == "screen"]
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.open_world_hint is True
    assert set(tool.input_schema["properties"]) == {"market", "sector"}
    description = " ".join((tool.description or "").split())
    sentence = server_module.INSTRUCTIONS.partition("screen lists ")[2]
    for text in (description, sentence):
        assert "not to buy" in text
        assert "isn't a forecast" in text


@pytest.mark.anyio
async def test_a_screen_writes_only_the_rates(tmp_path: Path) -> None:
    await screen(cache_for(provider(), tmp_path))

    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.glob("*/*")) == [
        "stocks/EURNOK=X",
        "stocks/EURUSD=X",
    ]
    assert [p.name for p in tmp_path.iterdir()] == ["stocks"]


@pytest.mark.anyio
async def test_open_calls_are_marked_scored_ones_are_not(tmp_path: Path) -> None:
    # @AC5
    cache = cache_for(provider(), tmp_path)
    before = await screen(cache)
    seed(
        cache,
        # 1: open, and its horizon has passed.
        decision_draft(
            decision_session=date(2026, 9, 1), horizon_ends=date(2026, 9, 29)
        ),
        decision_draft(),  # 2: newer on the same ticker, scored below.
        decision_draft(ticker="EQNR.OL", currency="NOK", exchange="XOSL"),  # 3: scored.
    )
    for scored in (2, 3):
        journal_of(cache).append_score(decision_score(scored))
    lines = journal_of(cache).path.read_bytes()

    content = await screen(cache)

    europe = content["markets"]["europe"]["stocks"]
    assert [(s["ticker"], s["open_call"]) for s in europe] == [
        ("ASML.AS", 1),
        ("EQNR.OL", None),
    ]
    for market in ("us", "europe"):
        assert tickers(content, market) == tickers(before, market)
    assert journal_of(cache).path.read_bytes() == lines


@pytest.mark.anyio
async def test_a_damaged_journal_fails_the_screen(tmp_path: Path) -> None:
    # @AC5
    fake = provider()
    cache = cache_for(fake, tmp_path)
    seed(cache, decision_draft())
    path = journal_of(cache).path
    with path.open("ab") as file:
        file.write(b"not json\n")

    result = await call(cache)

    assert result.is_error
    text = result.content[0].text
    assert str(path) in text
    assert "line 2" in text
    assert fake.screen_calls == []
