import json
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

import pytest

from fartt.data import Candle, History, Split, YFinanceProvider, session_after
from fartt.journal import BenchmarkClose, DecisionDraft
from fartt.server import server as server_module
from fartt.stock_cache import StockCache
from fartt.trade_plan import leg_costs
from tests.data.test_yfinance_provider import FakeTicker, frame
from tests.fakes import RISK_CONFIG, FakeProvider, buy_plan, decision_draft
from tests.test_server import (
    AAPL,
    AFTER_CLOSE,
    ASML,
    IWDA,
    cache_for,
    call,
    journal_of,
    seed,
    sessions,
)

DAYS = sessions("XAMS", 70)  # Up to 2026-10-29, AFTER_CLOSE's session
QUIET = (102.0, 103.0, 101.0, 102.0)  # Above the entry, between stop and target
ENTRY, STOP, TARGET = 100.0, 95.0, 115.0


def asml(sessions: dict[date, tuple[float, float, float, float]]) -> History:
    """ASML.AS on quiet sessions, but `sessions` (open, high, low, close)."""
    return History(
        [Candle(day, *sessions.get(day, QUIET), 1000.0) for day in DAYS], [], []
    )


def fake(
    sessions: dict[date, tuple[float, float, float, float]] | None = None,
) -> FakeProvider:
    return FakeProvider(
        histories={
            "ASML.AS": asml(sessions or {}),
            "IWDA.AS": History([Candle(d, *QUIET, 0.0) for d in DAYS], [], []),
        },
        listings={"ASML.AS": ASML, "AAPL": AAPL, "IWDA.AS": IWDA},
        now=AFTER_CLOSE,
    )


def after(based_on: date, n: int) -> date:
    return session_after("XAMS", based_on, n)


def planned_call(based_on: date, **changes: Any) -> DecisionDraft:
    """A buy on ASML.AS made on `based_on`'s close: entry 100, stop 95, target 115."""
    plan = buy_plan(
        based_on=based_on, last_close=102.0, atr=3.0, entry=ENTRY, stop=STOP,
        target=TARGET, valid_for=5,
    )  # fmt: skip
    fields: dict[str, Any] = {
        "decision_session": based_on,
        "close": 102.0,
        "horizon_ends": after(based_on, 20),
        "benchmark": BenchmarkClose(
            ticker="IWDA.AS", currency="EUR", session=based_on, close=102.0
        ),
        "plan": plan,
    }
    return decision_draft(**(fields | changes))


async def settle_positions(cache: StockCache) -> Any:
    return await call(cache, {}, "settle_positions")


def lines(cache: StockCache, kind: str) -> list[dict[str, Any]]:
    path = journal_of(cache).path
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    return [entry for entry in entries if entry["kind"] == kind]


B = DAYS[-15]  # The plan's session; its horizon ends after AFTER_CLOSE


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_a_reached_entry_is_filled_and_reported(tmp_path: Path) -> None:
    # @AC1
    cache = cache_for(fake({after(B, 2): (101.0, 102.0, 99.5, 101.0)}), tmp_path)
    (call_,) = seed(cache, planned_call(B))
    assert call_.plan is not None
    shares = call_.plan.shares

    result = await settle_positions(cache)

    assert not result.is_error, result.content
    content = result.structured_content
    costs = leg_costs(
        shares * ENTRY, None, "EUR", RISK_CONFIG.costs.exchanges["XAMS"],
        RISK_CONFIG.costs, "buy",
    )  # fmt: skip
    assert content["filled"] == [
        {
            "id": 1,
            "ticker": "ASML.AS",
            "session": after(B, 2).isoformat(),
            "price": ENTRY,
            "at_open": False,
            "shares": shares,
            "rate": None,
            "value": round(shares * ENTRY, 2),
            "costs": costs.model_dump(),
        }
    ]
    assert content["open"] == [
        {
            "id": 1,
            "ticker": "ASML.AS",
            "since": after(B, 2).isoformat(),
            "stop": STOP,
            "target": TARGET,
            "horizon_ends": after(B, 20).isoformat(),
        }
    ]
    assert (content["expired"], content["closed"], content["waiting"]) == ([], [], [])
    assert content["not_settled"] == []
    assert content["note"] is None
    (fill,) = lines(cache, "fill")
    assert (fill["decision_id"], fill["price"]) == (1, ENTRY)


@pytest.mark.anyio
async def test_a_plan_recorded_while_open_waits_from_the_next_session(
    tmp_path: Path,
) -> None:
    # @AC1 @AC5
    recent = DAYS[-3]
    under_way = after(recent, 1)
    dip = {under_way: (95.5, 103.0, 95.2, 102.0)}
    cache = cache_for(fake(dip), tmp_path)
    recorded_at = datetime.combine(under_way, time(14, 0), UTC)
    seed(cache, planned_call(recent, recorded_at=recorded_at))

    content = (await settle_positions(cache)).structured_content
    portfolio = (await call(cache, {}, "get_portfolio")).structured_content

    assert content["filled"] == []
    (waiting,) = content["waiting"]
    assert waiting["until"] == after(recent, 6).isoformat()
    (listed,) = portfolio["waiting"]
    assert listed["valid_until"] == after(recent, 6).isoformat()


@pytest.mark.anyio
async def test_an_unreached_plan_waits_then_expires(tmp_path: Path) -> None:
    # @AC3
    recent = DAYS[-3]
    cache = cache_for(fake(), tmp_path)
    seed(cache, planned_call(B), planned_call(recent))

    content = (await settle_positions(cache)).structured_content

    assert content["expired"] == [
        {"id": 1, "ticker": "ASML.AS", "session": after(B, 5).isoformat()}
    ]
    assert content["waiting"] == [
        {
            "id": 2,
            "ticker": "ASML.AS",
            "entry": ENTRY,
            "until": after(recent, 5).isoformat(),
        }
    ]
    assert [line["decision_id"] for line in lines(cache, "expiry")] == [1]


@pytest.mark.anyio
async def test_a_closed_position_is_reported(tmp_path: Path) -> None:
    # @AC4
    cache = cache_for(
        fake(
            {
                after(B, 2): (101.0, 102.0, 99.5, 101.0),
                after(B, 4): (98.0, 99.0, 94.0, 96.0),
            }
        ),
        tmp_path,
    )
    seed(cache, planned_call(B))

    content = (await settle_positions(cache)).structured_content

    (closed,) = content["closed"]
    (exit_,) = lines(cache, "exit")
    assert closed == {
        "id": 1,
        "ticker": "ASML.AS",
        **{
            k: v
            for k, v in exit_.items()
            if k not in ("kind", "decision_id", "settled_at")
        },
    }
    assert (closed["reason"], closed["price"]) == ("stop", STOP)
    assert content["open"] == []


@pytest.mark.anyio
async def test_settling_again_writes_nothing(tmp_path: Path) -> None:
    # @AC10
    cache = cache_for(fake({after(B, 2): (101.0, 102.0, 99.5, 101.0)}), tmp_path)
    seed(cache, planned_call(B), planned_call(DAYS[-30]))
    await settle_positions(cache)
    before = journal_of(cache).path.read_bytes()

    content = (await settle_positions(cache)).structured_content

    assert journal_of(cache).path.read_bytes() == before
    assert (content["filled"], content["expired"], content["closed"]) == ([], [], [])
    assert [position["id"] for position in content["open"]] == [1]


@pytest.mark.anyio
async def test_a_session_not_cached_is_not_settled_until_it_is(
    tmp_path: Path,
) -> None:
    # @AC12
    provider = fake({after(B, 2): (101.0, 102.0, 99.5, 101.0)})
    provider.reachable = False
    cache = cache_for(provider, tmp_path)
    seed(cache, planned_call(B))

    content = (await settle_positions(cache)).structured_content

    assert content["not_settled"] == [
        {
            "id": 1,
            "ticker": "ASML.AS",
            "reason": f"ASML.AS's candle for {after(B, 1).isoformat()} isn't "
            "available yet (the provider is unreachable)",
        }
    ]
    assert content["waiting"] == []
    assert lines(cache, "fill") == []

    provider.reachable = True
    content = (await settle_positions(cache)).structured_content

    assert [fill["id"] for fill in content["filled"]] == [1]
    assert content["not_settled"] == []


@pytest.mark.anyio
async def test_a_fill_whose_exit_waits_is_filled_and_not_settled(
    tmp_path: Path,
) -> None:
    # @AC12
    provider = fake({after(B, 2): (101.0, 102.0, 99.5, 101.0)})
    stored = provider.histories["ASML.AS"]
    gap = after(B, 4)
    provider.histories["ASML.AS"] = stored._replace(
        candles=[c for c in stored.candles if c.date != gap]
    )
    cache = cache_for(provider, tmp_path)
    seed(cache, planned_call(B))

    content = (await settle_positions(cache)).structured_content

    assert [fill["id"] for fill in content["filled"]] == [1]
    assert content["not_settled"] == [
        {
            "id": 1,
            "ticker": "ASML.AS",
            "reason": f"ASML.AS's candle for {gap.isoformat()} isn't available yet",
        }
    ]
    assert content["open"] == []


def split(provider: FakeProvider, day: date, ratio: float) -> None:
    """`provider` learns that ASML.AS split on `day`, at the same worth."""
    history = provider.histories["ASML.AS"]
    provider.histories["ASML.AS"] = History(
        [
            Candle(c.date, *(p / ratio for p in c[1:5]), c.volume)
            for c in history.candles
        ],
        [],
        [Split(day, ratio)],
    )


@pytest.mark.anyio
async def test_a_fill_from_before_a_split_stays_and_closes_after_it(
    tmp_path: Path,
) -> None:
    # @AC3 @AC6
    provider = fake(
        {
            after(B, 2): (101.0, 102.0, 99.5, 101.0),
            after(B, 9): (98.0, 99.0, 94.0, 96.0),
        }
    )
    provider.now = datetime.combine(after(B, 3), time(21, 0), tzinfo=UTC)
    cache = cache_for(provider, tmp_path)
    (call_,) = seed(cache, planned_call(B))
    assert call_.plan is not None
    first = (await settle_positions(cache)).structured_content
    assert [fill["id"] for fill in first["filled"]] == [1]
    (recorded,) = lines(cache, "fill")
    provider.now = AFTER_CLOSE
    split(provider, after(B, 6), 2.0)

    content = (await settle_positions(cache)).structured_content

    assert content["not_settled"] == []
    (closed,) = content["closed"]
    assert (closed["session"], closed["reason"], closed["price"]) == (
        after(B, 9).isoformat(),
        "stop",
        STOP / 2,
    )
    assert closed["value"] == call_.plan.shares * STOP
    assert lines(cache, "fill") == [recorded]


@pytest.mark.anyio
async def test_an_order_filled_after_a_split_is_stored_with_part_of_a_share(
    tmp_path: Path,
) -> None:
    # @AC1 @AC5
    provider = fake({after(B, 4): (101.0, 102.0, 99.5, 101.0)})
    split(provider, after(B, 3), 1.04)
    cache = cache_for(provider, tmp_path)
    (call_,) = seed(cache, planned_call(B))
    assert call_.plan is not None
    shares = call_.plan.shares * 1.04
    assert shares % 1 != 0

    content = (await settle_positions(cache)).structured_content

    (filled,) = content["filled"]
    assert (filled["price"], filled["shares"]) == (96.1538, shares)
    assert journal_of(cache).positions().fills[1].shares == shares


@pytest.mark.anyio
async def test_an_order_expired_across_a_split_frees_its_cash_and_slot(
    tmp_path: Path,
) -> None:
    # @AC2
    provider = fake()
    split(provider, after(B, 3), 10.0)
    cache = cache_for(provider, tmp_path)
    seed(cache, planned_call(B))

    content = (await call(cache, {}, "get_portfolio")).structured_content

    assert [line["id"] for line in content["settled"]["expired"]] == [1]
    assert content["settled"]["not_settled"] == []
    assert (content["waiting"], content["totals"]["reserved"]) == ([], 0)
    assert content["limits"]["room"] == content["limits"]["max_open_positions"]


@pytest.mark.anyio
async def test_running_plans_are_shown_in_todays_prices_after_a_split(
    tmp_path: Path,
) -> None:
    # @AC6
    recent = DAYS[-3]
    provider = fake({after(B, 2): (101.0, 102.0, 99.5, 101.0)})
    split(provider, DAYS[-1], 10.0)
    cache = cache_for(provider, tmp_path)
    _, waiting_call = seed(cache, planned_call(B), planned_call(recent))
    plan = waiting_call.plan
    assert plan is not None

    content = (await settle_positions(cache)).structured_content
    portfolio = (await call(cache, {}, "get_portfolio")).structured_content

    (open_,) = content["open"]
    assert (open_["id"], open_["stop"], open_["target"]) == (1, 9.5, 11.5)
    (waiting,) = content["waiting"]
    assert (waiting["id"], waiting["entry"]) == (2, 10.0)
    assert content["not_settled"] == portfolio["settled"]["not_settled"] == []
    (held,) = portfolio["open"]
    assert (held["entry"], held["stop"], held["target"]) == (10.0, 9.5, 11.5)
    (listed,) = portfolio["waiting"]
    assert (listed["entry"], listed["stop"], listed["target"], listed["shares"]) == (
        10.0,
        9.5,
        11.5,
        plan.shares * 10,
    )
    assert listed["reserved"] == round(plan.position_value + plan.costs.buy.total, 2)


def yahoo(
    now: list[datetime],
    until: date,
    ratio: float = 1.0,
) -> YFinanceProvider:
    """
    The real provider, whose Yahoo has ASML.AS up to `until`,
    split `ratio` for 1 on that day when it isn't 1, every row rescaled.

    """
    dip = {after(B, 2): (101.0, 102.0, 99.5, 101.0)}
    rows = [
        (
            c.date.isoformat(),
            [*(p / ratio for p in c[1:5]), c.close / ratio, c.volume, 0.0,
             ratio if c.date == until and ratio != 1.0 else 0.0],
        )
        for c in asml(dip).candles
        if c.date <= until
    ]  # fmt: skip
    ticker = FakeTicker(
        frame(rows, "Europe/Amsterdam"),
        info={"currency": "EUR", "quoteType": "EQUITY", "longName": "ASML"},
    )
    return YFinanceProvider(ticker_factory=lambda _: ticker, clock=lambda: now[0])


@pytest.mark.anyio
@pytest.mark.parametrize("hour", [10, 21])  # The split day's session, and after it
async def test_a_run_on_the_split_day_settles_as_one_after_the_close(
    tmp_path: Path, hour: int
) -> None:
    # @AC4 @AC6: Yahoo rescales its history while the split's session is open.
    now = [datetime.combine(after(B, 3), time(21, 0), UTC)]
    cache = StockCache(yahoo(now, after(B, 3)), tmp_path, clock=lambda: now[0])
    # One position open since B+2, one order waiting from B+4.
    seed(cache, planned_call(B), planned_call(after(B, 3)))
    await settle_positions(cache)
    (fill,) = lines(cache, "fill")
    now[0] = datetime.combine(after(B, 6), time(hour, 0), UTC)
    cache = StockCache(yahoo(now, after(B, 6), 10.0), tmp_path, clock=lambda: now[0])

    content = (await settle_positions(cache)).structured_content

    assert (content["filled"], content["closed"], content["expired"]) == ([], [], [])
    assert content["not_settled"] == []
    (open_,) = content["open"]
    assert (open_["id"], open_["stop"], open_["target"]) == (1, 9.5, 11.5)
    (waiting,) = content["waiting"]
    assert (waiting["id"], waiting["entry"]) == (2, 10.0)
    assert lines(cache, "fill") == [fill]
    assert lines(cache, "exit") == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("first", "later"),
    [(0.5, 0.0), (0.0, 0.5), (0.5, 0.5)],  # @AC1, @AC2, @AC3
)
async def test_a_dividend_on_either_row_of_a_session_is_in_the_result(
    tmp_path: Path, first: float, later: float
) -> None:
    # @AC5: Yahoo sends the ex-dividend session twice while the position is open.
    ex_date = after(B, 3)
    candles = asml(
        {
            after(B, 2): (101.0, 102.0, 99.5, 101.0),
            after(B, 4): (98.0, 99.0, 94.0, 96.0),
        }
    ).candles
    rows = [
        (
            f"{c.date} 17:30",
            [*c[1:5], c.close, c.volume, later if c.date == ex_date else 0.0, 0.0],
        )
        for c in candles
    ]
    midnight = [101.0, 102.0, 100.5, 101.5, 101.5, 7.0, first, 0.0]
    rows.append((f"{ex_date} 00:00", midnight))
    ticker = FakeTicker(
        frame(rows, "Europe/Amsterdam"),
        info={"currency": "EUR", "quoteType": "EQUITY", "longName": "ASML"},
    )
    yahoo_twice = YFinanceProvider(
        ticker_factory=lambda _: ticker, clock=lambda: AFTER_CLOSE
    )
    cache = StockCache(yahoo_twice, tmp_path, clock=lambda: AFTER_CLOSE)
    (call_,) = seed(cache, planned_call(B))
    assert call_.plan is not None

    content = (await settle_positions(cache)).structured_content

    (closed,) = content["closed"]
    assert closed["reason"] == "stop"
    assert closed["dividends"] == round(call_.plan.shares * 0.5, 2)
    served = await call(cache, {"ticker": "ASML.AS", "count": 60})
    assert [r for r in served.structured_content["rows"] if r[0] == str(ex_date)] == [
        [str(ex_date), *QUIET, 1000.0]
    ]


@pytest.mark.anyio
async def test_without_plans_the_lists_are_empty_with_a_note(tmp_path: Path) -> None:
    # @AC13
    cache = cache_for(fake(), tmp_path)
    seed(cache, decision_draft(direction="pass"))

    content = (await settle_positions(cache)).structured_content

    for name in ("filled", "expired", "closed", "open", "waiting", "not_settled"):
        assert content[name] == []
    assert content["note"] == "No call has a trade plan to settle."
    assert len(journal_of(cache).path.read_text().splitlines()) == 1


@pytest.mark.anyio
async def test_with_every_plan_settled_the_note_says_so(tmp_path: Path) -> None:
    # @AC13
    cache = cache_for(fake(), tmp_path)
    seed(cache, planned_call(B))
    await settle_positions(cache)

    content = (await settle_positions(cache)).structured_content

    assert content["expired"] == []
    assert content["note"] == (
        "No plan is waiting or open: 0 closed, 1 expired. Nothing to settle."
    )


@pytest.mark.anyio
async def test_a_damaged_journal_is_a_tool_error(tmp_path: Path) -> None:
    cache = cache_for(fake(), tmp_path)
    seed(cache, planned_call(B))
    with journal_of(cache).path.open("ab") as file:
        file.write(b"not json\n")

    result = await settle_positions(cache)

    assert result.is_error
    assert str(journal_of(cache).path) in result.content[0].text


def test_the_instructions_name_settle_positions() -> None:
    assert "settle_positions" in server_module.INSTRUCTIONS


async def positions(cache: StockCache, **arguments: Any) -> dict[int, Any]:
    result = await call(cache, arguments, "get_decisions")
    assert not result.is_error, result.content
    return {
        entry["id"]: entry["position"]
        for entry in result.structured_content["decisions"]
    }


@pytest.mark.anyio
async def test_get_decisions_shows_the_position(tmp_path: Path) -> None:
    # @AC1 @AC3
    cache = cache_for(
        fake(
            {
                after(B, 2): (101.0, 102.0, 99.5, 101.0),
                after(DAYS[-30], 1): (101.0, 102.0, 99.5, 101.0),
                after(DAYS[-30], 3): (98.0, 99.0, 94.0, 96.0),
            }
        ),
        tmp_path,
    )
    seed(
        cache,
        planned_call(B),
        planned_call(DAYS[-30]),
        planned_call(DAYS[-40]),
        planned_call(DAYS[-2]),
    )
    unsettled = {"fill": None, "exit": None, "expiry": None}
    assert await positions(cache) == {
        n: {"state": "waiting", **unsettled} for n in (1, 2, 3, 4)
    }

    await settle_positions(cache)
    shown = await positions(cache)

    stored = journal_of(cache).positions()

    def dumped(line: Any) -> Any:
        return line.model_dump(mode="json")

    assert shown[1] == {
        "state": "open",
        "fill": dumped(stored.fills[1]),
        "exit": None,
        "expiry": None,
    }
    assert shown[2] == {
        "state": "closed",
        "fill": dumped(stored.fills[2]),
        "exit": dumped(stored.exits[2]),
        "expiry": None,
    }
    assert shown[3] == {
        "state": "expired",
        "fill": None,
        "exit": None,
        "expiry": dumped(stored.expiries[3]),
    }
    assert shown[4] == {"state": "waiting", **unsettled}
    assert await positions(cache, id=2) == {2: shown[2]}


@pytest.mark.anyio
async def test_a_call_without_a_plan_has_no_position(tmp_path: Path) -> None:
    # @AC13
    cache = cache_for(fake(), tmp_path)
    seed(cache, decision_draft(direction="pass"))

    assert await positions(cache) == {1: None}
    assert await positions(cache, id=1) == {1: None}


@pytest.mark.anyio
async def test_positions_read_the_same_after_a_restart(tmp_path: Path) -> None:
    # @AC11
    cache = cache_for(
        fake(
            {
                after(B, 2): (101.0, 102.0, 99.5, 101.0),
                after(DAYS[-30], 1): (101.0, 102.0, 99.5, 101.0),
                after(DAYS[-30], 3): (98.0, 99.0, 94.0, 96.0),
            }
        ),
        tmp_path,
    )
    seed(cache, planned_call(B), planned_call(DAYS[-30]), planned_call(DAYS[-40]))
    await settle_positions(cache)
    before = await call(cache, {}, "get_decisions")

    restarted = cache_for(fake(), tmp_path)
    after_restart = await call(restarted, {}, "get_decisions")

    assert after_restart.structured_content == before.structured_content


def without(provider: FakeProvider, *missing: date) -> History:
    stored = provider.histories["ASML.AS"]
    return stored._replace(candles=[c for c in stored.candles if c.date not in missing])


NEVER_PUBLISHED = (
    "Never published by the provider, so treated as days without trading "
    "(the last close before them counts): "
)


@pytest.mark.anyio
async def test_a_position_is_settled_on_a_late_session(tmp_path: Path) -> None:
    # @AC3
    gap = after(B, 4)  # 10 newer sessions have closed
    provider = fake(
        {
            after(B, 2): (101.0, 102.0, 99.5, 101.0),
            gap: (96.0, 97.0, 94.0, 96.0),
        }
    )
    complete = provider.histories["ASML.AS"]
    provider.histories["ASML.AS"] = without(provider, gap)
    cache = cache_for(provider, tmp_path)
    seed(cache, planned_call(B))
    waiting = (await settle_positions(cache)).structured_content
    assert len(waiting["not_settled"]) == 1
    assert waiting["note"] is None

    provider.histories["ASML.AS"] = complete
    content = (await settle_positions(cache)).structured_content

    (closed,) = content["closed"]
    assert (closed["session"], closed["reason"]) == (gap.isoformat(), "stop")
    assert content["not_settled"] == []


@pytest.mark.anyio
async def test_a_session_never_published_is_passed_over_and_named(
    tmp_path: Path,
) -> None:
    # @AC5 @AC7
    gap = after(B, 3)  # 11 newer sessions have closed
    provider = fake({after(B, 2): (101.0, 102.0, 99.5, 101.0)})
    provider.histories["ASML.AS"] = without(provider, gap)
    cache = cache_for(provider, tmp_path)
    seed(cache, planned_call(B))

    content = (await settle_positions(cache)).structured_content

    assert [position["id"] for position in content["open"]] == [1]
    assert content["not_settled"] == []
    assert content["note"] == f"{NEVER_PUBLISHED}ASML.AS {gap.isoformat()}."


@pytest.mark.anyio
async def test_old_sessions_not_asked_for_yet_are_never_passed_over(
    tmp_path: Path,
) -> None:
    # @AC4: unreachable, or an empty answer, since the plan was made.
    provider = fake()
    now = provider.now
    provider.now = datetime.combine(B, time(21, 0), UTC)
    cache = cache_for(provider, tmp_path)
    cache.update("ASML.AS")
    seed(cache, planned_call(B))
    provider.now = now
    complete = provider.histories["ASML.AS"]

    provider.reachable = False
    unreachable = (await settle_positions(cache)).structured_content
    provider.reachable = True
    provider.histories["ASML.AS"] = History([], [], [])
    empty = (await settle_positions(cache)).structured_content

    for content in (unreachable, empty):
        assert content["not_settled"][0]["reason"].endswith(
            "isn't available yet (the provider is unreachable)"
        )
        assert content["note"] is None
    assert lines(cache, "expiry") == []

    provider.histories["ASML.AS"] = complete
    assert len((await settle_positions(cache)).structured_content["expired"]) == 1
