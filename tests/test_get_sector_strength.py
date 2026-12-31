import json
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from fartt.data import SECTORS, History, Listing, calendar_for
from fartt.market_config import MarketConfig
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
    AFTER_CLOSE,
    AFTER_CLOSE_27,
    cache_for,
    journal_of,
    sessions,
)

EUROPE = MARKET_CONFIG.sectors.europe.by_sector()
US = MARKET_CONFIG.sectors.us.by_sector()


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def climbing(exchange: str, slope: float, count: int = 140) -> History:
    days = sessions(exchange, count)
    return History(
        [stock_candle(day, 100.0 + slope * i) for i, day in enumerate(days)], [], []
    )


def provider(now: datetime = AFTER_CLOSE) -> FakeProvider:
    """
    Both markets' indices and funds, ASML.AS and AAPL. The k-th sector's fund
    rises k + 1 times as fast as the index's 0.05 a session, so technology is
    last and communication services first.

    """
    histories: dict[str, History] = {}
    listings: dict[str, Listing] = {}

    def add(
        ticker: str,
        slope: float,
        currency: str,
        sector: Any = None,
    ) -> None:
        exchange = calendar_for(ticker)
        histories[ticker] = climbing(exchange, slope)
        listings[ticker] = Listing(
            ticker, f"{ticker} name", currency, exchange, sector=sector
        )

    for funds, index, currency in [(US, "SPY", "USD"), (EUROPE, "IMEU.AS", "EUR")]:
        add(index, 0.05, currency)
        for k, ticker in enumerate(funds.values()):
            add(ticker, 0.05 * (k + 1), currency)
    add("ASML.AS", 0.1, "EUR", "technology")
    add("AAPL", 0.1, "USD", "technology")
    return FakeProvider(histories, listings, now=now)


def add_norwegian(fake: FakeProvider) -> None:
    fake.histories["EQNR.OL"] = climbing("XOSL", 0.1)
    fake.listings["EQNR.OL"] = Listing(
        "EQNR.OL", "Equinor ASA", "NOK", "XOSL", sector="energy"
    )
    fake.histories["EURNOK=X"] = climbing("24/5", 0.001, 200)
    fake.listings["EURNOK=X"] = Listing("EURNOK=X", "EUR/NOK", "NOK", "24/5")


async def call(
    cache: StockCache,
    ticker: str = "ASML.AS",
    config: MarketConfig = MARKET_CONFIG,
) -> Any:
    server = build_server(cache, journal_of(cache), RISK_CONFIG, config, SCREEN_CONFIG)
    async with Client(server) as client:
        return await client.call_tool("get_sector_strength", {"ticker": ticker})


async def strength(
    cache: StockCache,
    ticker: str = "ASML.AS",
    config: MarketConfig = MARKET_CONFIG,
) -> Any:
    result = await call(cache, ticker, config)
    assert not result.is_error, result.content
    return result.structured_content


def rows(content: Any) -> dict[str, Any]:
    return {row["sector"]: row for row in content["sectors"]}


@pytest.mark.anyio
async def test_a_european_stock_gets_the_european_sectors(tmp_path: Path) -> None:
    # @AC1
    content = await strength(cache_for(provider(), tmp_path), " asml.as ")

    assert (content["ticker"], content["name"]) == ("ASML.AS", "ASML.AS name")
    assert content["market"] == "europe"
    assert content["index"]["ticker"] == "IMEU.AS"
    sectors = content["sectors"]
    assert [r["sector"] for r in sectors] == list(reversed(SECTORS))
    assert [r["rank"] for r in sectors] == list(range(1, 12))
    assert [r["ticker"] for r in sectors] == list(reversed(EUROPE.values()))
    for row in sectors:
        assert row["strength_6m"] is not None
        assert row["strength_3m"] is not None
    assert content["periods"]["6m"] == {
        "sessions": 126,
        "start": "2026-05-06",
        "end": "2026-10-29",
    }
    assert content["periods"]["3m"]["sessions"] == 63
    assert content["is_current"] is True
    assert (content["warning"], content["note"]) == (None, None)
    stock = content["stock"]
    assert (stock["sector"], stock["rank"], stock["ranked"]) == ("technology", 11, 11)
    assert stock["strength_6m"] is not None
    assert stock["sector_strength_6m"] == 0.0


@pytest.mark.anyio
async def test_a_us_stock_gets_the_us_sectors(tmp_path: Path) -> None:
    # @AC1
    fake = provider()

    content = await strength(cache_for(fake, tmp_path), "AAPL")

    assert content["market"] == "us"
    assert content["index"]["ticker"] == "SPY"
    assert {r["ticker"] for r in content["sectors"]} == set(US.values())
    assert content["periods"]["6m"]["start"] == "2026-04-30"
    assert content["is_current"] is True
    fetched = {ticker for ticker, _ in fake.history_calls}
    assert not fetched & {*EUROPE.values(), "IMEU.AS"}


@pytest.mark.anyio
async def test_a_stock_in_nok_is_compared_in_eur(tmp_path: Path) -> None:
    # @AC2
    fake = provider()
    add_norwegian(fake)

    content = await strength(cache_for(fake, tmp_path), "EQNR.OL")

    assert content["stock"]["strength_6m"] is not None
    assert content["stock"]["strength_3m"] is not None
    assert "EURNOK=X" in {ticker for ticker, _ in fake.history_calls}

    del fake.listings["EURNOK=X"]
    content = await strength(cache_for(fake, tmp_path / "other"), "EQNR.OL")

    assert content["stock"]["strength_6m"] is None
    assert content["stock"]["strength_3m"] is None
    assert "EUR/NOK" in content["note"]


@pytest.mark.anyio
async def test_a_stock_without_a_sector_says_so(tmp_path: Path) -> None:
    # @AC3
    fake = provider()
    fake.listings["ASML.AS"] = fake.listings["ASML.AS"]._replace(sector=None)

    content = await strength(cache_for(fake, tmp_path))

    assert (content["stock"]["sector"], content["stock"]["rank"]) == (None, None)
    assert content["stock"]["ranked"] == 11
    assert "gives no sector for ASML.AS" in content["note"]


def forget_sector(assets_dir: Path, ticker: str) -> None:
    path = assets_dir / "stocks" / ticker / "listing.json"
    fields = json.loads(path.read_text())
    del fields["sector"]
    path.write_text(json.dumps(fields))


@pytest.mark.anyio
async def test_a_stock_cached_before_sectors_gets_one(tmp_path: Path) -> None:
    # @AC3
    fake = provider()
    cache = cache_for(fake, tmp_path)
    cache.update("ASML.AS")
    forget_sector(tmp_path, "ASML.AS")

    content = await strength(cache)

    assert content["stock"]["sector"] == "technology"
    listing = cache.listing("ASML.AS")
    assert listing is not None and listing.sector == "technology"

    forget_sector(tmp_path, "ASML.AS")
    fake.unreachable = {"ASML.AS"}
    content = await strength(cache)

    assert content["stock"]["sector"] is None
    assert "couldn't be asked" in content["note"]


@pytest.mark.anyio
async def test_a_known_sector_isnt_asked_for_again(tmp_path: Path) -> None:
    fake = provider()
    cache = cache_for(fake, tmp_path)
    await strength(cache)
    fake.listings["ASML.AS"] = fake.listings["ASML.AS"]._replace(sector="energy")

    content = await strength(cache)

    assert content["stock"]["sector"] == "technology"


@pytest.mark.anyio
async def test_a_fund_behind_is_ranked_and_named(tmp_path: Path) -> None:
    # @AC5
    fake = provider(now=AFTER_CLOSE_27)
    cache = cache_for(fake, tmp_path)
    await strength(cache)
    fake.now = AFTER_CLOSE
    fake.unreachable = {"STK.PA"}

    content = await strength(cache)

    assert [r["rank"] for r in content["sectors"]] == list(range(1, 12))
    assert content["periods"]["6m"]["end"] == "2026-10-27"
    assert content["periods"]["3m"]["end"] == "2026-10-27"
    assert content["is_current"] is False
    warning = content["warning"]
    assert "STK.PA" in warning
    assert "unreachable" in warning
    assert "2026-10-29" in warning
    for ticker in [*EUROPE.values(), "IMEU.AS", "ASML.AS"]:
        assert ticker == "STK.PA" or ticker not in warning

    fake.unreachable = set()
    stored = fake.histories["STK.PA"]
    fake.histories["STK.PA"] = History(
        [c for c in stored.candles if c.date <= date(2026, 10, 27)], [], []
    )
    content = await strength(cache)

    assert "STK.PA" in content["warning"]
    assert "hasn't published" in content["warning"]
    assert "unreachable" not in content["warning"]


def not_listed(fake: FakeProvider, ticker: str) -> None:
    del fake.listings[ticker]


def no_history(fake: FakeProvider, ticker: str) -> None:
    fake.histories[ticker] = History([], [], [])


def unreachable(fake: FakeProvider, ticker: str) -> None:
    fake.unreachable = {ticker}


def too_short(fake: FakeProvider, ticker: str) -> None:
    fake.histories[ticker] = climbing(calendar_for(ticker), 0.05, 100)


@pytest.mark.anyio
@pytest.mark.parametrize("break_it", [not_listed, no_history, unreachable])
async def test_a_fund_that_cant_be_served_leaves_the_others(
    tmp_path: Path, break_it: Callable[[FakeProvider, str], None]
) -> None:
    # @AC6
    fake = provider()
    break_it(fake, "STK.PA")

    content = await strength(cache_for(fake, tmp_path))

    last = content["sectors"][-1]
    assert (last["sector"], last["ticker"]) == ("technology", "STK.PA")
    assert (last["rank"], last["strength_6m"], last["strength_3m"]) == (
        None,
        None,
        None,
    )
    assert "STK.PA" in last["note"]
    assert [r["rank"] for r in content["sectors"][:-1]] == list(range(1, 11))
    assert content["stock"]["rank"] is None


@pytest.mark.anyio
@pytest.mark.parametrize("break_it", [not_listed, no_history, unreachable, too_short])
async def test_an_index_that_cant_be_served_is_an_error(
    tmp_path: Path, break_it: Callable[[FakeProvider, str], None]
) -> None:
    # @AC6
    fake = provider()
    break_it(fake, "IMEU.AS")

    result = await call(cache_for(fake, tmp_path))

    assert result.is_error
    text = result.content[0].text
    assert "IMEU.AS" in text
    assert "market.toml" in text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("ticker", "says"),
    [
        ("NOPE", "doesn't know NOPE"),
        ("VOD.L", "outside the universe"),
        ("NEW.AS", "NEW.AS"),
        ("EURUSD=X", "exchange rate"),
    ],
)
async def test_a_ticker_it_cant_use_is_an_error(
    tmp_path: Path, ticker: str, says: str
) -> None:
    fake = provider()
    fake.listings["NEW.AS"] = Listing("NEW.AS", "New", "EUR", "XAMS")
    fake.histories["NEW.AS"] = History([], [], [])

    result = await call(cache_for(fake, tmp_path), ticker)

    assert result.is_error
    assert says in result.content[0].text


@pytest.mark.anyio
@pytest.mark.parametrize("ticker", ["XLK", "SPY"])
async def test_an_etf_or_a_fund_of_the_ranking_works(
    tmp_path: Path, ticker: str
) -> None:
    content = await strength(cache_for(provider(), tmp_path), ticker)

    assert len(content["sectors"]) == 11
    assert content["stock"]["sector"] is None
    if ticker == "SPY":
        assert content["stock"]["strength_6m"] == 0.0
        assert content["stock"]["strength_3m"] == 0.0


@pytest.mark.anyio
async def test_the_config_decides_the_funds(tmp_path: Path) -> None:
    # @AC7
    sectors = MARKET_CONFIG.sectors
    europe = sectors.europe.model_copy(update={"technology": "ASML.AS"})
    config = MARKET_CONFIG.model_copy(
        update={"sectors": sectors.model_copy(update={"europe": europe})}
    )

    content = await strength(cache_for(provider(), tmp_path), config=config)

    assert rows(content)["technology"]["ticker"] == "ASML.AS"


@pytest.mark.anyio
async def test_a_cache_it_cant_read_is_a_tool_error(tmp_path: Path) -> None:
    (tmp_path / "stocks").mkdir()
    (tmp_path / "stocks" / "STK.PA").write_text("not a folder")

    result = await call(cache_for(provider(), tmp_path))

    assert result.is_error
    text = result.content[0].text
    assert "STK.PA" in text
    assert "operator" in text


@pytest.mark.anyio
async def test_the_answer_stays_within_4000_characters(tmp_path: Path) -> None:
    fake = provider()
    content = await strength(cache_for(fake, tmp_path))
    assert len(json.dumps(content)) < 4000

    fake.unreachable = set(EUROPE.values())
    content = await strength(cache_for(fake, tmp_path / "other"))
    assert all(r["note"] for r in content["sectors"])
    assert len(json.dumps(content)) < 4000


@pytest.mark.anyio
async def test_the_description_says_it_doesnt_forecast(tmp_path: Path) -> None:
    # @AC8
    cache = cache_for(provider(), tmp_path)
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )
    async with Client(server) as client:
        tools = (await client.list_tools()).tools

    tool = next(t for t in tools if t.name == "get_sector_strength")
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.open_world_hint is True
    assert "doesn't forecast" in " ".join((tool.description or "").split())
    sentence = server_module.INSTRUCTIONS.split("get_sector_strength ")[1]
    assert "doesn't forecast" in sentence.split(". ")[0]
