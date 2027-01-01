"""The compare_peers tool, in process on a fake provider."""

import json
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from fartt.data import History, Listing, MarketName, calendar_for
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
    industry_listing,
    stock_candle,
    stock_fundamentals,
    yearly_sheets,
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


def company(
    fake: FakeProvider, ticker: str, close: float = 100.0, **changes: Any
) -> None:
    """A company the provider serves and its industry search finds."""
    exchange = calendar_for(ticker)
    currency = "USD" if exchange == "XNYS" else "EUR"
    days = sessions(exchange, 3)
    fake.histories[ticker] = History([stock_candle(d, close) for d in days], [], [])
    fake.listings[ticker] = Listing(ticker, f"{ticker} name", currency, exchange)
    fake.statements[ticker] = stock_fundamentals(**({"currency": currency} | changes))
    market: MarketName = "us" if exchange == "XNYS" else "europe"
    fake.industry.setdefault(market, []).append(
        industry_listing(ticker, market_cap=6.4e9 * (1.25 if market == "us" else 1))
    )


def fake_provider(**changes: Any) -> FakeProvider:
    """ASML.AS at 125 after 299 sessions at 100, three peers in Europe, one in the US."""
    fake = provider([])
    days = sessions("XAMS", 300)
    closes = [100.0] * 299 + [125.0]
    fake.histories["ASML.AS"] = History(
        [stock_candle(d, c) for d, c in zip(days, closes, strict=True)], [], []
    )
    fake.statements["ASML.AS"] = stock_fundamentals(
        **({"yearly_balance_sheets": yearly_sheets()} | changes)
    )
    for pair, currency, rate in [("EURUSD=X", "USD", 1.25), ("EURNOK=X", "NOK", 10.0)]:
        fx = [stock_candle(day, rate) for day in sessions("24/5", 5)]
        fake.histories[pair] = History(fx, [], [])
        fake.listings[pair] = Listing(pair, pair, currency, "24/5")
    company(fake, "AAA.AS")
    company(fake, "BBB.PA", income_ttm=income_ttm(net_income=200))
    company(fake, "CCC.PA", income_ttm=income_ttm(net_income=400))
    company(fake, "DDD")
    fake.industry["europe"].append(
        industry_listing("ASML.AS", name="ASML Holding N.V.")
    )
    return fake


def server_for(cache: StockCache) -> Any:
    return build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )


async def call(
    cache: StockCache, ticker: str = "ASML.AS", tool: str = "compare_peers"
) -> Any:
    async with Client(server_for(cache)) as client:
        return await client.call_tool(tool, {"ticker": ticker})


async def compare(cache: StockCache, ticker: str = "ASML.AS") -> Any:
    result = await call(cache, ticker)
    assert not result.is_error, result.content
    return result.structured_content


def reasons(content: Any) -> dict[str, str]:
    return {m["field"]: m["reason"] for m in content["missing"]}


def tickers(content: Any) -> list[str]:
    return [p["ticker"] for p in content["peers"]]


@pytest.mark.anyio
async def test_a_stock_beside_its_peers(tmp_path: Path) -> None:
    # @AC1 @AC2 @AC4
    fake = fake_provider()
    content = await compare(cache_for(fake, tmp_path), " asml.as ")

    assert (content["ticker"], content["market"]) == ("ASML.AS", "europe")
    assert (content["industry"], content["market_value"]) == (
        "semiconductors",
        8_000_000_000,
    )
    assert content["based_on"] == "2026-10-29"
    assert content["peers"][0] == {
        "pe": 20.0, "pb": 6.4, "ev_to_ebitda": 13.0,
        "ticker": "AAA.AS", "name": "AAA.AS name", "market": "europe",
        "market_value": 6_400_000_000, "is_current": True, "note": None,
    }  # fmt: skip
    assert tickers(content) == ["AAA.AS", "BBB.PA", "CCC.PA", "DDD"]
    assert content["against_peers"]["pe"] == {
        "stock": 25.0,
        "all": {"median": 20.0, "peers": 4, "lower": 3},
        "own_market": {"median": 20.0, "peers": 3, "lower": 2},
    }
    assert content["note"] == "1 of the 4 peers is listed in the US market."
    assert (content["is_current"], content["missing"]) == (True, [])
    assert fake.industry_calls == [
        ("europe", ("semiconductors",), {"EUR": 2e9, "USD": 2.5e9, "NOK": 20e9}),
        ("us", ("semiconductors",), {"EUR": 2e9, "USD": 2.5e9, "NOK": 20e9}),
    ]


@pytest.mark.anyio
async def test_a_stock_beside_its_own_past(tmp_path: Path) -> None:  # @AC5
    content = await compare(cache_for(fake_provider(), tmp_path))

    assert content["against_past"]["pe"] == {
        "now": 26.6667, "low": 21.3333, "median": 25.6, "high": 26.6667,
        "position": 1.0, "start": "2025-08-28", "end": "2026-10-29",
        "sessions": 300, "left_out": 0,
    }  # fmt: skip
    assert "trailing twelve months to 2026-09-30" in content["sources"]["peer_basis"]
    assert "90 days" in content["sources"]["past_basis"]
    assert "2025-12-31" in content["sources"]["past_basis"]


@pytest.mark.anyio
async def test_a_peers_ratios_are_get_fundamentals_own(tmp_path: Path) -> None:
    # @AC3
    fake = fake_provider()
    company(fake, "EEE.PA", income_ttm=income_ttm(net_income=-1, ebitda=-1))
    cache = cache_for(fake, tmp_path)

    content = await compare(cache)

    assert "EEE.PA" in tickers(content)
    for peer in content["peers"]:
        own = await call(cache, peer["ticker"], "get_fundamentals")
        valuation = own.structured_content["valuation"]
        for ratio in ("pe", "pb", "ev_to_ebitda"):
            assert peer[ratio] == valuation[ratio]
    (losing,) = [p for p in content["peers"] if p["ticker"] == "EEE.PA"]
    assert (losing["pe"], losing["ev_to_ebitda"]) == (None, None)
    assert losing["note"] == "pe: a loss; ev_to_ebitda: EBITDA is zero or negative"


@pytest.mark.anyio
async def test_an_adr_gets_peers_and_no_past(tmp_path: Path) -> None:  # @AC5
    sheets = yearly_sheets(ordinary_shares=[320] * 4)
    content = await compare(
        cache_for(fake_provider(yearly_balance_sheets=sheets), tmp_path)
    )

    assert len(content["peers"]) == 4
    assert content["against_past"] is None
    assert content["sources"]["past_basis"] is None
    assert "one ordinary share" in reasons(content)["against_past"]


@pytest.mark.anyio
async def test_one_market_failing_leaves_the_other(tmp_path: Path) -> None:  # @AC6
    fake = fake_provider()
    fake.unscreenable.add("europe")
    content = await compare(cache_for(fake, tmp_path))

    assert tickers(content) == ["DDD"]
    assert "European market couldn't be searched" in content["warning"]
    assert "Try again later" in content["warning"]


def both_unsearchable(fake: FakeProvider) -> None:
    fake.unscreenable.update(("us", "europe"))


def unknown_industry(fake: FakeProvider) -> None:
    fake.known_industry = False


def no_industry(fake: FakeProvider) -> None:
    statements = fake.statements["ASML.AS"]
    fake.statements["ASML.AS"] = statements.model_copy(update={"industry": None})


def nobody_found(fake: FakeProvider) -> None:
    fake.industry = {}


def no_market_value(fake: FakeProvider) -> None:
    statements = fake.statements["ASML.AS"]
    fake.statements["ASML.AS"] = statements.model_copy(update={"market_value": None})


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("set_up", "phrase", "has_past"),
    [
        (both_unsearchable, "couldn't be searched", True),
        (unknown_industry, "semiconductors", True),
        (no_industry, "no industry", True),
        (nobody_found, "no other company", True),
        (no_market_value, "market value isn't known", False),
    ],
)
async def test_without_peers_the_past_is_still_returned(
    tmp_path: Path, set_up: Any, phrase: str, has_past: bool
) -> None:  # @AC6
    fake = fake_provider()
    set_up(fake)

    content = await compare(cache_for(fake, tmp_path))

    assert (content["peers"], content["against_peers"]) == (None, None)
    assert phrase in reasons(content)["peers"]
    assert (content["against_past"] is not None) is has_past
    if not has_past:
        assert "against_past" in reasons(content)


@pytest.mark.anyio
async def test_a_peer_that_cant_be_served_shows_why(tmp_path: Path) -> None:  # @AC6
    fake = fake_provider()
    fake.unreachable.add("AAA.AS")
    del fake.statements["BBB.PA"]

    content = await compare(cache_for(fake, tmp_path))

    assert len(content["peers"]) == 4
    first, second = content["peers"][:2]
    for peer, phrase in ((first, "unreachable"), (second, "no financial statements")):
        assert (peer["pe"], peer["pb"], peer["ev_to_ebitda"]) == (None, None, None)
        assert peer["is_current"] is False
        assert phrase in peer["note"]
    assert content["against_peers"]["pe"]["all"] == {
        "median": None,
        "peers": 2,
        "lower": 2,
    }


@pytest.mark.anyio
async def test_a_stale_peer_is_marked_and_counted(tmp_path: Path) -> None:  # @AC6
    fake = fake_provider()
    fake.now = AFTER_CLOSE_27
    cache = cache_for(fake, tmp_path)
    await compare(cache)
    fake.now = AFTER_CLOSE
    fake.unreachable.add("AAA.AS")

    content = await compare(cache)

    (peer,) = [p for p in content["peers"] if p["ticker"] == "AAA.AS"]
    assert peer["is_current"] is False
    assert peer["note"] == "as of 2026-10-27"
    assert peer["pe"] == 20.0
    assert content["against_peers"]["pe"]["all"]["peers"] == 4
    assert content["is_current"] is True


@pytest.mark.anyio
async def test_statements_from_before_this_story(tmp_path: Path) -> None:
    fake = fake_provider()
    cache = cache_for(fake, tmp_path)
    await compare(cache)
    path = cache.directory("ASML.AS") / "fundamentals.json"
    stored = json.loads(path.read_text())
    del stored["version"]
    for name in ("yearly_balance_sheets", "quarterly_balance_sheets"):
        for sheet in stored["fundamentals"][name]:
            sheet.pop("ordinary_shares", None)
            sheet.pop("cash", None)
    path.write_text(json.dumps(stored))
    fake.unreachable.add("ASML.AS")

    content = await compare(cache)

    assert content["against_past"] is None
    assert "can't be checked" in reasons(content)["against_past"]
    assert content["is_current"] is False


def with_a_fund(fake: FakeProvider) -> None:
    days = sessions("XNYS", 3)
    fake.histories["SPY"] = History([stock_candle(d) for d in days], [], [])
    fake.listings["SPY"] = Listing("SPY", "SPDR S&P 500", "USD", "XNYS")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("ticker", "phrase"),
    [
        ("NOPE", "Check the ticker"),
        ("VOD.L", "outside the universe"),
        ("EURUSD=X", "is an exchange rate"),
        ("SPY", "no financial statements"),
    ],
)
async def test_what_get_fundamentals_refuses_is_refused(
    tmp_path: Path, ticker: str, phrase: str
) -> None:  # @AC6
    fake = fake_provider()
    with_a_fund(fake)

    result = await call(cache_for(fake, tmp_path), ticker)

    assert result.is_error
    assert phrase in result.content[0].text


@pytest.mark.anyio
async def test_an_old_exchange_rate_is_named(tmp_path: Path) -> None:
    fake = fake_provider()
    old = fake.histories["EURUSD=X"]
    fake.histories["EURUSD=X"] = History(
        [c for c in old.candles if c.date.isoformat() <= "2026-10-26"], [], []
    )

    content = await compare(cache_for(fake, tmp_path))

    assert "DDD" in tickers(content)
    assert "EUR/USD" in content["warning"]
    assert "2026-10-26" in content["warning"]


@pytest.mark.anyio
async def test_the_answer_stays_within_6000_characters(tmp_path: Path) -> None:
    fake = fake_provider(total_debt=481 * MILLION)
    fake.industry["us"] = []
    peers = [f"PEER{letter}" for letter in "ABCDEFGH"]
    for ticker in peers:
        company(
            fake,
            ticker,
            income_ttm=income_ttm(net_income=-1, ebitda=-1),
            quarterly_balance_sheets=(balance_sheet(equity=-1),),
        )
    fake.industry["us"] = [
        listing._replace(name=f"{listing.ticker} ".ljust(50, "x"))
        for listing in fake.industry["us"]
    ]
    fake.unscreenable.add("europe")
    fake.now = AFTER_CLOSE_27
    cache = cache_for(fake, tmp_path)
    await compare(cache)
    fake.now = AFTER_CLOSE
    fake.unreachable.update(["ASML.AS", *peers])

    content = await compare(cache)

    assert len(content["peers"]) == 8
    assert len(json.dumps(content)) < 6000


@pytest.mark.anyio
async def test_the_description_isnt_a_verdict(tmp_path: Path) -> None:
    async with Client(server_for(cache_for(fake_provider(), tmp_path))) as client:
        tools = (await client.list_tools()).tools
    tool = next(t for t in tools if t.name == "compare_peers")

    assert tool.annotations is not None
    assert tool.annotations.read_only_hint and tool.annotations.open_world_hint
    description = " ".join((tool.description or "").split())
    sentence = server_module.INSTRUCTIONS.split("compare_peers puts")[1].split(". ")[0]
    for text in (description, sentence):
        assert "isn't a reason to buy" in text
        assert "isn't a verdict" in text
