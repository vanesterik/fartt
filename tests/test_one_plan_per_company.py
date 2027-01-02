"""One open position or waiting plan per company (#223)."""

from datetime import date
from pathlib import Path
from typing import Any

import anyio
import pytest

from fartt.data import Listing
from fartt.journal import Decision, DecisionDraft
from fartt.stock_cache import StockCache
from tests.fakes import FakeProvider, buy_plan, decision_draft
from tests.test_buys_at_once import recorded, slow_provider
from tests.test_plan_trade import PLAN, plan_trade, provider, record, trip
from tests.test_server import cache_for, history, journal_of, seed, sessions

HELD = "an open position in ASML.AS (call #1)"
WAITING = "a waiting plan on ASML.AS (call #1)"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def with_new_york(fake: FakeProvider, name: str = "ASML Holding N.V.") -> FakeProvider:
    """`fake` with ASML's New York listing too, called `name`."""
    fake.listings["ASML"] = Listing("ASML", name, "USD", "XNYS")
    fake.histories["ASML"] = history(sessions("XNYS", 30))
    return fake


def waiting() -> DecisionDraft:
    """A buy on ASML.AS whose order waits from 2026-10-30 on."""
    return decision_draft(plan=buy_plan())


def bought(**changes: Any) -> DecisionDraft:
    """
    A buy on ASML.AS after 2026-10-26's close at a limit of 126, which
    2026-10-27's low reaches: settling fills it, and it stays open.

    """
    plan: dict[str, Any] = {
        "based_on": date(2026, 10, 26),
        "last_close": 126.0,
        "atr": 2.0,
        "entry": 126.0,
        "stop": 120.0,
        "target": 150.0,
    }
    for name in ("entry", "stop", "target", "valid_for"):
        if name in changes:
            plan[name] = changes.pop(name)
    session = date(2026, 10, 26)
    return decision_draft(decision_session=session, plan=buy_plan(**plan), **changes)


def reason(result: Any) -> str:
    """A refusal's words, after the SDK's "Error executing tool <name>: "."""
    assert result.is_error, result.structured_content
    return result.content[0].text.split(": ", 1)[1]


async def refused(cache: StockCache, ticker: str) -> str:
    """Both tools refuse a buy on `ticker` in the same words, recording nothing."""
    before: list[Decision] = journal_of(cache).decisions()
    planned = reason(await plan_trade(cache, ticker=ticker))
    assert reason(await record(cache, ticker=ticker, plan=PLAN)) == planned
    assert journal_of(cache).decisions() == before
    assert planned.endswith("Nothing was recorded.")
    return planned


@pytest.mark.anyio
@pytest.mark.parametrize(("earlier", "named"), [(bought(), HELD), (waiting(), WAITING)])
@pytest.mark.parametrize("ticker", ["ASML.AS", "asml.as", "ASML"])
async def test_a_second_buy_on_a_company_is_refused(
    tmp_path: Path, earlier: DecisionDraft, named: str, ticker: str
) -> None:
    # @AC1 @AC2 @AC3 @AC4 @AC5
    cache = cache_for(with_new_york(provider()), tmp_path)
    seed(cache, earlier)

    text = await refused(cache, ticker)

    assert named in text
    assert f"ASML Holding N.V. ({ticker.upper()}) is already in the portfolio" in text


@pytest.mark.anyio
async def test_every_position_and_plan_on_the_company_is_named(tmp_path: Path) -> None:
    # @AC3: a journal from before this rule can hold several.
    cache = cache_for(provider(), tmp_path)
    seed(cache, bought(), waiting())

    text = await refused(cache, "ASML.AS")

    assert f"{HELD}, a waiting plan on ASML.AS (call #2)" in text


@pytest.mark.anyio
async def test_a_buy_on_another_company_is_accepted(tmp_path: Path) -> None:
    # @AC4
    cache = cache_for(with_new_york(provider(), name="Another N.V."), tmp_path)
    seed(cache, bought())

    for ticker in ("AAPL", "ASML"):
        result = await plan_trade(cache, ticker=ticker)
        assert not result.is_error, result.content


@pytest.mark.anyio
@pytest.mark.parametrize(
    "earlier",
    [
        bought(horizon_ends=date(2026, 10, 28)),
        bought(entry=110.0, stop=100.0, target=140.0, valid_for=2),
    ],
    ids=["closed", "expired"],
)
async def test_a_buy_is_accepted_once_settling_ends_the_earlier_one(
    tmp_path: Path, earlier: DecisionDraft
) -> None:
    # @AC6: neither call is scored, and the run itself closes or expires it.
    cache = cache_for(provider(), tmp_path)
    seed(cache, earlier)

    result = await record(cache, plan=PLAN)

    assert not result.is_error, result.content
    positions = journal_of(cache).positions()
    assert len(positions.exits) + len(positions.expiries) == 1
    assert journal_of(cache).scores() == {}
    assert recorded(tmp_path) == ["ASML.AS", "ASML.AS"]


@pytest.mark.anyio
async def test_a_pass_on_a_held_stock_is_recorded(tmp_path: Path) -> None:
    # @AC7
    cache = cache_for(provider(), tmp_path)
    seed(cache, bought())
    assert HELD in reason(await plan_trade(cache))

    result = await record(cache, direction="pass")

    assert not result.is_error, result.content
    assert [d.direction for d in journal_of(cache).decisions()] == ["buy", "pass"]


@pytest.mark.anyio
async def test_a_tripped_kill_switch_is_named_first(tmp_path: Path) -> None:
    cache = cache_for(provider(), tmp_path)
    trip(cache)
    seed(cache, waiting())

    assert "kill switch tripped" in await refused(cache, "ASML.AS")


@pytest.mark.anyio
async def test_the_company_is_named_before_the_open_position_limit(
    tmp_path: Path,
) -> None:
    cache = cache_for(provider(), tmp_path)
    small = decision_draft(plan=buy_plan(portfolio_value=3100.0))
    seed(cache, *[small] * 8)

    text = await refused(cache, "ASML.AS")

    assert "already in the portfolio" in text
    assert "a waiting plan on ASML.AS (call #8)" in text
    assert "open-position limit" not in text


@pytest.mark.anyio
async def test_two_buys_on_one_stock_at_once_record_one(tmp_path: Path) -> None:
    cache = cache_for(slow_provider([]), tmp_path)
    results: list[Any] = []

    async def buy() -> None:
        results.append(await record(cache, plan=PLAN))

    async with anyio.create_task_group() as group:
        group.start_soon(buy)
        group.start_soon(buy)

    assert recorded(tmp_path) == ["ASML.AS"]
    assert sorted(result.is_error for result in results) == [False, True]


@pytest.mark.anyio
async def test_a_waiting_plan_without_a_cached_listing_blocks_its_ticker_only(
    tmp_path: Path,
) -> None:
    # The stock cache was deleted and Yahoo can't answer for ADYEN.AS.
    fake = provider()
    fake.unreachable = {"ADYEN.AS"}
    cache = cache_for(fake, tmp_path)
    plan = buy_plan(ticker="ADYEN.AS")
    seed(cache, decision_draft(ticker="ADYEN.AS", plan=plan))

    result = await plan_trade(cache)

    assert not result.is_error, result.content
