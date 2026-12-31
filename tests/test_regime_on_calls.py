import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from fartt.data import History
from fartt.market_config import Indices, MarketConfig, RegimeConfig
from fartt.server import build_server
from fartt.stock_cache import StockCache
from tests.fakes import MARKET_CONFIG, RISK_CONFIG, SCREEN_CONFIG, FakeProvider
from tests.test_get_market_regime import (
    FALLING,
    RISING,
    call,
    closing,
    no_history,
    not_listed,
    provider,
    unreachable,
)
from tests.test_server import (
    AAPL,
    AFTER_CLOSE,
    AFTER_CLOSE_27,
    ASML,
    IWDA,
    cache_for,
    decision,
    journal_of,
)

# Passes every risk limit on ASML.AS closing at RISING[-1] (114.95).
PLAN = {"entry": 115.0, "stop": 110.0, "target": 130.0, "valid_for": 5}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def market(now: datetime = AFTER_CLOSE) -> FakeProvider:
    """SPY risk-on, IMEU.AS risk-off, and two stocks and the benchmark."""
    fake = provider(now)
    fake.histories |= {
        "ASML.AS": closing("XAMS", RISING),
        "AAPL": closing("XNYS", RISING),
        "IWDA.AS": closing("XAMS", RISING),
    }
    fake.listings |= {"ASML.AS": ASML, "AAPL": AAPL, "IWDA.AS": IWDA}
    return fake


async def record(
    cache: StockCache, config: MarketConfig = MARKET_CONFIG, **changes: Any
) -> Any:
    return await call(cache, "record_decision", decision(**changes), config)


def fetched(fake: FakeProvider) -> set[str]:
    return {ticker for ticker, _ in fake.history_calls}


def short(fake: FakeProvider) -> None:
    fake.histories["IMEU.AS"] = closing("XAMS", FALLING[-30:])


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("ticker", "direction", "market_name"),
    [
        ("AAPL", "pass", "us"),
        ("ASML.AS", "pass", "europe"),
        ("ASML.AS", "buy", "europe"),
    ],
)
async def test_a_call_is_stamped_with_its_markets_regime(
    tmp_path: Path, ticker: str, direction: str, market_name: str
) -> None:
    # @AC1
    cache = cache_for(market(), tmp_path)
    plan = {"plan": PLAN} if direction == "buy" else {}

    result = await record(cache, ticker=ticker, direction=direction, **plan)

    assert not result.is_error, result.content
    stamp = result.structured_content["regime"]
    judged = (await call(cache)).structured_content[market_name]
    assert stamp == {**judged, "market": market_name, "high_volatility": 0.25}
    assert stamp["state"] == {"us": "risk_on", "europe": "risk_off"}[market_name]
    (stored,) = journal_of(cache).decisions()
    assert stored.regime is not None
    assert stored.regime.model_dump(mode="json") == stamp


@pytest.mark.anyio
async def test_only_the_stocks_own_index_is_fetched(tmp_path: Path) -> None:
    # @AC1
    fake = market()

    await record(cache_for(fake, tmp_path))

    assert "IMEU.AS" in fetched(fake)
    assert "SPY" not in fetched(fake)


@pytest.mark.anyio
async def test_no_argument_sets_the_regime(tmp_path: Path) -> None:
    # @AC2
    cache = cache_for(market(), tmp_path)
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )
    async with Client(server) as client:
        tools = (await client.list_tools()).tools

    tool = next(t for t in tools if t.name == "record_decision")
    assert set(tool.input_schema["properties"]) == {
        "ticker",
        "direction",
        "horizon",
        "reasoning",
        "signals",
        "source",
        "plan",
    }
    assert tool.description is not None
    assert "regime" in tool.description


@pytest.mark.anyio
@pytest.mark.parametrize("stance", ["for", "against"])
async def test_a_market_regime_signal_leaves_the_stamp(
    tmp_path: Path, stance: str
) -> None:
    # @AC2
    cache = cache_for(market(), tmp_path)
    signal = {"name": "market_regime", "stance": stance, "note": "risk_on"}

    without = await record(cache)
    with_signal = await record(cache, signals=[signal])

    stamp = with_signal.structured_content["regime"]
    assert stamp == without.structured_content["regime"]
    assert stamp["state"] == "risk_off"


@pytest.mark.anyio
async def test_an_unreachable_stale_index_is_stamped_as_stale(tmp_path: Path) -> None:
    # @AC3
    fake = market(now=AFTER_CLOSE_27)
    cache = cache_for(fake, tmp_path)
    cache.update("IMEU.AS")
    fake.now = AFTER_CLOSE
    fake.unreachable = {"IMEU.AS"}

    result = await record(cache)

    assert not result.is_error, result.content
    stamp = result.structured_content["regime"]
    assert (stamp["state"], stamp["based_on"]) == ("risk_off", "2026-10-27")
    assert stamp["is_current"] is False
    assert "2 sessions behind" in stamp["warning"]


@pytest.mark.anyio
async def test_an_index_session_yahoo_hasnt_published_is_stamped_as_stale(
    tmp_path: Path,
) -> None:
    # @AC3
    fake = market()
    fake.histories["IMEU.AS"] = History(closing("XAMS", FALLING).candles[:-1], [], [])

    result = await record(cache_for(fake, tmp_path))

    assert not result.is_error, result.content
    stamp = result.structured_content["regime"]
    assert stamp["based_on"] == "2026-10-28"
    assert stamp["is_current"] is False
    assert "hasn't published 2026-10-29" in stamp["warning"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("break_index", "reason"),
    [
        (not_listed, "doesn't know IMEU.AS"),
        (no_history, "no closed sessions"),
        (unreachable, "Nothing is cached for IMEU.AS"),
        (short, "sma_200 needs 205 sessions"),
    ],
)
async def test_an_index_without_a_state_doesnt_refuse_the_call(
    tmp_path: Path, break_index: Any, reason: str
) -> None:
    # @AC4
    fake = market()
    break_index(fake)
    cache = cache_for(fake, tmp_path)

    result = await record(cache)

    assert not result.is_error, result.content
    stamp = result.structured_content["regime"]
    assert (stamp["state"], stamp["market"]) == (None, "europe")
    assert stamp["high_volatility"] == 0.25
    assert reason in stamp["note"]
    assert len(journal_of(cache).decisions()) == 1


@pytest.mark.anyio
async def test_an_index_cache_it_cant_read_records_nothing(tmp_path: Path) -> None:
    (tmp_path / "stocks").mkdir()
    (tmp_path / "stocks" / "IMEU.AS").write_text("not a folder")
    cache = cache_for(market(), tmp_path)

    result = await record(cache)

    assert result.is_error
    assert "IMEU.AS" in result.content[0].text
    assert not journal_of(cache).path.exists()


@pytest.mark.anyio
@pytest.mark.parametrize("refused_for", ["plan", "benchmark"])
async def test_a_refused_call_fetches_no_index(
    tmp_path: Path, refused_for: str
) -> None:
    fake = market()
    changes: dict[str, Any] = {}
    if refused_for == "plan":
        # A reward-to-risk below the minimum.
        changes = {"direction": "buy", "plan": PLAN | {"target": 116.0}}
    else:
        fake.histories["IWDA.AS"] = History(
            closing("XAMS", RISING).candles[:-1], [], []
        )
    cache = cache_for(fake, tmp_path)

    result = await record(cache, **changes)

    assert result.is_error
    assert not fetched(fake) & {"SPY", "IMEU.AS"}
    assert journal_of(cache).decisions() == []


@pytest.mark.anyio
async def test_a_call_on_the_index_itself_is_stamped(tmp_path: Path) -> None:
    cache = cache_for(market(), tmp_path)

    result = await record(cache, ticker="SPY")

    assert not result.is_error, result.content
    stamp = result.structured_content["regime"]
    assert (stamp["ticker"], stamp["market"], stamp["state"]) == (
        "SPY",
        "us",
        "risk_on",
    )


@pytest.mark.anyio
async def test_a_stamp_stays_as_recorded(tmp_path: Path) -> None:
    # @AC6
    fake = market()
    cache = cache_for(fake, tmp_path)
    recorded = (await record(cache)).structured_content["regime"]
    fake.histories["IMEU.AS"] = closing("XAMS", RISING)
    shutil.rmtree(cache.directory("IMEU.AS"))
    changed = MarketConfig(
        source=tmp_path / "market.toml",
        regime=RegimeConfig(
            high_volatility=0.4, indices=Indices(us="SPY", europe="ASML.AS")
        ),
        sectors=MARKET_CONFIG.sectors,
    )

    now = (await call(cache, config=changed)).structured_content
    listed = await call(cache, "get_decisions", {"id": 1}, changed)

    assert (now["europe"]["state"], now["high_volatility"]) == ("risk_on", 0.4)
    assert listed.structured_content["decisions"][0]["regime"] == recorded


@pytest.mark.anyio
async def test_a_stamp_says_since_when_the_state_holds(tmp_path: Path) -> None:
    # @AC8
    fake = market()
    fake.histories["SPY"] = closing("XNYS", [*RISING[:-1], 108.0])
    cache = cache_for(fake, tmp_path)

    result = await record(cache, ticker="AAPL", direction="pass")

    assert not result.is_error, result.content
    stamp = result.structured_content["regime"]
    assert (stamp["since"], stamp["previous_state"]) == ("2026-10-29", "risk_on")
    (stored,) = journal_of(cache).decisions()
    assert stored.regime is not None
    assert stored.regime.model_dump(mode="json") == stamp
