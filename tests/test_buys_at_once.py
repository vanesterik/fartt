"""Buys recorded at the same moment, in one server and in two (#222)."""

import subprocess
import sys
import threading
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import anyio
import anyio.to_thread
import pytest
from mcp import Client

from fartt.data import History, Listing
from fartt.journal import Journal
from fartt.server import build_server
from fartt.stock_cache import StockCache
from tests.fakes import MARKET_CONFIG, RISK_CONFIG, SCREEN_CONFIG, FakeProvider
from tests.test_plan_trade import PLAN, provider, record
from tests.test_server import cache_for, call, history, journal_of, sessions

CAPITAL = RISK_CONFIG.limits.starting_capital
MAX_OPEN = RISK_CONFIG.limits.max_open_positions
# Sized by its risk to about €1,150, so 8 of them fit the cash. PLAN takes
# €1,923.92 with its costs, so 5 of those fit.
SMALL_PLAN = {"entry": 128.0, "stop": 108.0, "target": 180.0, "valid_for": 3}

# Holds the lock of a buy until it's killed, as a server in the middle of one.
HOLD = """
import sys, time
from pathlib import Path
from fartt.journal import Journal
with Journal(Path(sys.argv[1])).buying():
    print("held", flush=True)
    time.sleep(60)
"""


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def slow_provider(tickers: Sequence[str]) -> FakeProvider:
    """
    `provider()` with `tickers` too, each fetch taking a moment: without the
    lock, every buy has valued the portfolio before the first is written.

    """
    fake = provider()
    for ticker in tickers:
        fake.listings[ticker] = Listing(ticker, f"{ticker} N.V.", "EUR", "XAMS")
        fake.histories[ticker] = history(sessions("XAMS", 30))
    serve_history = fake.history

    def slow_history(ticker: str, start: date | None) -> History:
        time.sleep(0.05)
        return serve_history(ticker, start)

    fake.history = slow_history  # type: ignore[method-assign]
    return fake


async def buy_at_once(
    assets_dir: Path, servers: int, buys: int, plan: dict[str, Any]
) -> list[str]:
    """
    Send `buys` buys on different stocks at once, spread over `servers`
    servers that share `assets_dir`: the texts of the refused ones.

    """
    tickers = [f"S{i}.AS" for i in range(buys)]
    fake = slow_provider(tickers)
    refused: list[str] = []

    async def serve(mine: Sequence[str]) -> None:
        cache = cache_for(fake, assets_dir)
        server = build_server(
            cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
        )

        async def buy(ticker: str) -> None:
            arguments = {
                "ticker": ticker,
                "direction": "buy",
                "horizon": 20,
                "reasoning": "Trend up, support holding.",
                "signals": [{"name": "trend", "stance": "for"}],
                "source": "named",
                "plan": plan,
            }
            result: Any = await client.call_tool("record_decision", arguments)
            if result.is_error:
                refused.append(result.content[0].text)

        async with Client(server) as client, anyio.create_task_group() as group:
            for ticker in mine:
                group.start_soon(buy, ticker)

    async with anyio.create_task_group() as group:
        for i in range(servers):
            group.start_soon(serve, tickers[i::servers])
    return refused


def recorded(assets_dir: Path) -> list[str]:
    return [d.ticker for d in Journal(assets_dir / "journal").decisions()]


@pytest.mark.anyio
@pytest.mark.parametrize("servers", [1, 2])
async def test_buys_at_once_stay_within_the_open_position_limit(
    tmp_path: Path, servers: int
) -> None:
    # @AC1 @AC3 @AC4
    refused = await buy_at_once(tmp_path, servers, 10, SMALL_PLAN)

    assert len(set(recorded(tmp_path))) == MAX_OPEN
    assert len(recorded(tmp_path)) == MAX_OPEN
    assert len(refused) == 10 - MAX_OPEN
    for text in refused:
        assert f"open-position limit of {MAX_OPEN} is reached" in text
        assert text.endswith("Nothing was recorded.")


@pytest.mark.anyio
@pytest.mark.parametrize("servers", [1, 2])
async def test_buys_at_once_never_reserve_more_than_the_free_cash(
    tmp_path: Path, servers: int
) -> None:
    # @AC2 @AC3 @AC4
    refused = await buy_at_once(tmp_path, servers, 7, PLAN)

    stored = Journal(tmp_path / "journal").decisions()
    plans = [d.plan for d in stored if d.plan is not None]
    reserved = sum(plan.position_value + plan.costs.buy.total for plan in plans)
    assert len(stored) == len(plans) == 5
    assert reserved <= CAPITAL
    assert len(refused) == 2
    for text in refused:
        assert f"free cash of €{CAPITAL - reserved:,.2f}" in text
        assert text.endswith("Nothing was recorded.")


@contextmanager
def another_server_buying(directory: Path) -> Generator[subprocess.Popen[str]]:
    """Another process in the middle of a buy on the journal in `directory`."""
    with subprocess.Popen(
        [sys.executable, "-c", HOLD, str(directory)],
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert process.stdout is not None
            assert process.stdout.readline() == "held\n"
            yield process
        finally:
            process.kill()


@pytest.mark.anyio
async def test_a_buy_waits_for_another_servers_and_goes_on_once_that_is_killed(
    tmp_path: Path,
) -> None:
    # @AC3 @AC5
    cache = cache_for(provider(), tmp_path)
    results: list[Any] = []

    async def buy() -> None:
        results.append(await record(cache, plan=PLAN))

    with another_server_buying(tmp_path / "journal") as other:
        async with anyio.create_task_group() as group:
            group.start_soon(buy)
            await anyio.sleep(0.5)
            waited = not results and not recorded(tmp_path)
            other.kill()

    assert waited
    assert not results[0].is_error, results[0].content
    assert recorded(tmp_path) == ["ASML.AS"]


def block_history(
    fake: FakeProvider, ticker: str
) -> tuple[threading.Event, threading.Event]:
    """Hold up `ticker`'s fetch: set once it has started, and to let it go on."""
    started, release = threading.Event(), threading.Event()
    serve_history = fake.history

    def blocking_history(asked: str, start: date | None) -> History:
        if asked == ticker:
            started.set()
            release.wait(timeout=10)
        return serve_history(asked, start)

    fake.history = blocking_history  # type: ignore[method-assign]
    return started, release


async def the_others(cache: StockCache) -> list[Any]:
    """A pass, get_portfolio, settle_positions and plan_trade, one by one."""
    return [
        await record(cache, ticker="AAPL", direction="pass"),
        await call(cache, {}, "get_portfolio"),
        await call(cache, {}, "settle_positions"),
        await call(cache, {"ticker": "AAPL"} | PLAN, "plan_trade"),
    ]


@pytest.mark.anyio
async def test_the_other_tools_work_while_a_buy_is_being_recorded(
    tmp_path: Path,
) -> None:
    # @AC6
    fake = provider()
    started, release = block_history(fake, "ASML.AS")
    cache = cache_for(fake, tmp_path)

    async with anyio.create_task_group() as group:
        group.start_soon(lambda: record(cache, plan=PLAN))
        assert await anyio.to_thread.run_sync(started.wait, 5)
        others = await the_others(cache)
        during = recorded(tmp_path)
        release.set()

    for result in others:
        assert not result.is_error, result.content
    assert during == ["AAPL"]  # The pass came first: the buy was still going on
    assert recorded(tmp_path) == ["AAPL", "ASML.AS"]


@pytest.mark.anyio
async def test_a_buy_that_cannot_take_the_lock_is_a_tool_error(tmp_path: Path) -> None:
    cache = cache_for(provider(), tmp_path)
    (tmp_path / "journal").write_text("")  # A file where the folder should be

    result = await record(cache, plan=PLAN)

    assert result.is_error
    text = result.content[0].text
    assert f"The journal at {journal_of(cache).path} can't be read" in text
    assert "The operator must fix the file" in text
