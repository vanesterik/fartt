import json
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from loguru import logger
from mcp import Client

from fartt.data import Candle, Dividend, History, Listing
from fartt.journal import BenchmarkClose, DecisionDraft, Journal, PlanScore, Score
from fartt.server import build_server
from fartt.server import server as server_module
from fartt.stock_cache import StockCache
from tests.fakes import (
    MARKET_CONFIG,
    RISK_CONFIG,
    SCREEN_CONFIG,
    FakeProvider,
    buy_plan,
    decision_draft,
    exit_line,
    fill_line,
)
from tests.test_server import (
    AAPL,
    AFTER_CLOSE,
    ASML,
    IWDA,
    cache_for,
    call,
    get_decisions,
    history,
    journal_of,
    seed,
    sessions,
)

# A call made after 2026-09-01's close whose 20-session horizon ended on
# 2026-09-29; AFTER_CLOSE (2026-10-29) is well past it.
START = date(2026, 9, 1)
END = date(2026, 9, 29)
EURUSD = Listing("EURUSD=X", "EUR/USD", "USD", "24/5")


def fx_history(days: list[date]) -> History:
    return History(
        [
            Candle(day, 1.1, 1.1, 1.1, round(1.1 + 0.001 * i, 4), 0.0)
            for i, day in enumerate(days)
        ],
        [],
        [],
    )


def fake(**histories: History) -> FakeProvider:
    stored = {
        "ASML.AS": history(sessions("XAMS", 70)),
        "AAPL": history(sessions("XNYS", 70)),
        "IWDA.AS": history(sessions("XAMS", 70), first=50.0),
        "EURUSD=X": fx_history(sessions("24/5", 70, last=date(2026, 10, 28))),
    }
    return FakeProvider(
        histories=stored | histories,
        listings={"ASML.AS": ASML, "AAPL": AAPL, "IWDA.AS": IWDA, "EURUSD=X": EURUSD},
        now=AFTER_CLOSE,
    )


def past_call(**changes: Any) -> DecisionDraft:
    fields: dict[str, Any] = {
        "decision_session": START,
        "horizon_ends": END,
        "benchmark": BenchmarkClose(
            ticker="IWDA.AS", currency="EUR", session=START, close=50.0
        ),
    }
    return decision_draft(**(fields | changes))


def apple_call(**changes: Any) -> DecisionDraft:
    return past_call(ticker="AAPL", currency="USD", exchange="XNYS", **changes)


# When 10 and 11 newer sessions of Amsterdam have closed since END.
TEN_LATER = datetime(2026, 10, 13, 21, 0, tzinfo=UTC)
ELEVEN_LATER = datetime(2026, 10, 14, 21, 0, tzinfo=UTC)


def without(missing: date, first: float = 100.0) -> History:
    """Amsterdam's 70 sessions with their usual closes, but `missing`."""
    stored = history(sessions("XAMS", 70), first=first)
    return stored._replace(candles=[c for c in stored.candles if c.date != missing])


def close_on(provider: FakeProvider, ticker: str, day: date) -> float:
    return next(c.close for c in provider.histories[ticker].candles if c.date == day)


async def score_decisions(cache: StockCache) -> Any:
    return await call(cache, {}, "score_decisions")


def score_lines(cache: StockCache) -> list[dict[str, Any]]:
    path = journal_of(cache).path
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    return [line for line in lines if line["kind"] == "score"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_a_due_call_is_scored_and_stored(tmp_path: Path) -> None:
    # @AC1 @AC3 @AC4
    provider = fake()
    cache = cache_for(provider, tmp_path)
    seed(cache, past_call())

    result = await score_decisions(cache)

    assert not result.is_error, result.content
    content = result.structured_content
    stock = round(
        close_on(provider, "ASML.AS", END) / close_on(provider, "ASML.AS", START) - 1, 6
    )
    benchmark = round(
        close_on(provider, "IWDA.AS", END) / close_on(provider, "IWDA.AS", START) - 1, 6
    )
    assert content["scored"] == [
        {
            "id": 1,
            "ticker": "ASML.AS",
            "direction": "buy",
            "decision_session": "2026-09-01",
            "horizon_ends": "2026-09-29",
            "return": stock,
            "benchmark_return": benchmark,
            "excess_return": round(stock - benchmark, 6),
            "right": stock - benchmark > 0,
        }
    ]
    assert content["not_scored"] == []
    assert content["running"] == 0
    assert content["already_scored"] == 0
    assert content["note"] is None
    lines = score_lines(cache)
    assert len(lines) == 1
    assert lines[0]["decision_id"] == 1
    assert lines[0]["return"] == stock


@pytest.mark.anyio
async def test_a_call_recorded_while_open_is_scored_from_that_days_close(
    tmp_path: Path,
) -> None:
    # @AC6
    provider = fake()
    cache = cache_for(provider, tmp_path)
    seed(cache, past_call(recorded_at=datetime(2026, 9, 2, 12, 0, tzinfo=UTC)))

    result = await score_decisions(cache)

    start = date(2026, 9, 2)
    stock = round(
        close_on(provider, "ASML.AS", END) / close_on(provider, "ASML.AS", start) - 1, 6
    )
    (scored,) = result.structured_content["scored"]
    assert scored["return"] == stock
    assert scored["decision_session"] == "2026-09-01"
    (line,) = score_lines(cache)
    assert line["start"]["session"] == "2026-09-02"
    assert line["benchmark"]["start"]["session"] == "2026-09-02"


@pytest.mark.anyio
async def test_dividends_after_the_decision_count(tmp_path: Path) -> None:
    # @AC1 @AC5
    stored = history(sessions("XAMS", 70))
    provider = fake(
        **{
            "ASML.AS": History(
                stored.candles,
                [Dividend(START, 1.0), Dividend(date(2026, 9, 2), 2.0)],
                [],
            )
        }
    )
    cache = cache_for(provider, tmp_path)
    seed(cache, past_call())

    result = await score_decisions(cache)

    start = close_on(provider, "ASML.AS", START)
    end = close_on(provider, "ASML.AS", END)
    assert result.structured_content["scored"][0]["return"] == round(
        (end + 2.0) / start - 1, 6
    )


@pytest.mark.anyio
async def test_a_usd_call_uses_the_cached_rates(tmp_path: Path) -> None:
    # @AC2
    provider = fake()
    cache = cache_for(provider, tmp_path)
    seed(cache, apple_call())

    result = await score_decisions(cache)

    assert not result.is_error, result.content
    rate_start = close_on(provider, "EURUSD=X", START)
    rate_end = close_on(provider, "EURUSD=X", END)
    expected = round(
        close_on(provider, "AAPL", END)
        / rate_end
        / (close_on(provider, "AAPL", START) / rate_start)
        - 1,
        6,
    )
    assert result.structured_content["scored"][0]["return"] == expected
    stored = journal_of(cache).scores()[1]
    assert (stored.start.rate, stored.end.rate) == (rate_start, rate_end)


@pytest.mark.anyio
async def test_scoring_twice_scores_nothing(tmp_path: Path) -> None:
    # @AC6
    cache = cache_for(fake(), tmp_path)
    seed(cache, past_call())
    await score_decisions(cache)
    before = journal_of(cache).path.read_bytes()

    result = await score_decisions(cache)

    assert result.structured_content["scored"] == []
    assert result.structured_content["already_scored"] == 1
    assert journal_of(cache).path.read_bytes() == before


@pytest.mark.anyio
async def test_a_running_call_is_counted_not_scored(tmp_path: Path) -> None:
    # @AC8
    cache = cache_for(fake(), tmp_path)
    seed(cache, decision_draft())  # horizon ends 2026-11-26

    result = await score_decisions(cache)

    content = result.structured_content
    assert content["running"] == 1
    assert content["scored"] == content["not_scored"] == []
    assert content["note"] == "No open call's horizon has passed; 1 is running."
    assert journal_of(cache).scores() == {}
    listed = await get_decisions(cache)
    assert listed.structured_content["decisions"][0]["status"] == "open"


@pytest.mark.anyio
async def test_unreachable_without_the_data_stays_open(tmp_path: Path) -> None:
    # @AC7
    provider = fake()
    provider.reachable = False
    cache = cache_for(provider, tmp_path)
    seed(cache, past_call())

    result = await score_decisions(cache)

    assert not result.is_error, result.content
    assert result.structured_content["scored"] == []
    assert result.structured_content["not_scored"] == [
        {
            "id": 1,
            "ticker": "ASML.AS",
            "horizon_ends": "2026-09-29",
            "reason": "ASML.AS's close for 2026-09-01 isn't available yet "
            "(the provider is unreachable)",
        }
    ]
    listed = await get_decisions(cache)
    assert listed.structured_content["decisions"][0]["status"] == "open"

    provider.reachable = True
    later = await score_decisions(cache)

    assert [c["id"] for c in later.structured_content["scored"]] == [1]


@pytest.mark.anyio
async def test_unreachable_with_the_data_cached_scores(tmp_path: Path) -> None:
    # @AC7
    provider = fake()
    cache = cache_for(provider, tmp_path)
    for ticker in ("AAPL", "IWDA.AS", "EURUSD=X"):
        cache.update(ticker)
    seed(cache, apple_call())
    provider.reachable = False

    result = await score_decisions(cache)

    assert [c["id"] for c in result.structured_content["scored"]] == [1]


@pytest.mark.anyio
async def test_another_tickers_outage_isnt_blamed(tmp_path: Path) -> None:
    # @AC7: AAPL's candle isn't published; IWDA.AS, stale but holding the
    # sessions the score needs, is the one the provider can't answer for.
    aapl = [day for day in sessions("XNYS", 70) if day != END]
    iwda = [day for day in sessions("XAMS", 70) if day <= date(2026, 10, 1)]
    provider = fake(**{"AAPL": history(aapl), "IWDA.AS": history(iwda, first=50.0)})
    cache = cache_for(provider, tmp_path)
    cache.update("IWDA.AS")
    provider.unreachable.add("IWDA.AS")
    provider.now = datetime(2026, 10, 5, 21, 0, tzinfo=UTC)  # 4 sessions later
    seed(cache, apple_call())

    result = await score_decisions(cache)

    assert result.structured_content["not_scored"][0]["reason"] == (
        "AAPL's close for 2026-09-29 isn't available yet"
    )


@pytest.mark.anyio
async def test_an_unpublished_candle_stays_open(tmp_path: Path) -> None:
    # @AC7
    provider = fake(**{"ASML.AS": without(END)})
    provider.now = TEN_LATER
    cache = cache_for(provider, tmp_path)
    seed(cache, past_call())

    result = await score_decisions(cache)

    assert result.structured_content["not_scored"][0]["reason"] == (
        "ASML.AS's close for 2026-09-29 isn't available yet"
    )
    assert journal_of(cache).scores() == {}


@pytest.mark.anyio
async def test_a_rate_not_closed_yet_stays_open(tmp_path: Path) -> None:
    # @AC7
    rates = fx_history(sessions("24/5", 70, last=date(2026, 9, 28)))
    cache = cache_for(fake(**{"EURUSD=X": rates}), tmp_path)
    seed(cache, apple_call())

    result = await score_decisions(cache)

    assert result.structured_content["not_scored"][0]["reason"] == (
        "the EUR/USD rate for 2026-09-29 isn't available yet"
    )


@pytest.mark.anyio
async def test_a_delisted_ticker_stays_open(tmp_path: Path) -> None:
    cache = cache_for(fake(), tmp_path)
    seed(cache, past_call(ticker="XYZ.AS"), past_call())

    result = await score_decisions(cache)

    content = result.structured_content
    assert content["not_scored"] == [
        {
            "id": 1,
            "ticker": "XYZ.AS",
            "horizon_ends": "2026-09-29",
            "reason": "Yahoo no longer lists XYZ.AS",
        }
    ]
    assert [c["id"] for c in content["scored"]] == [2]


@pytest.mark.anyio
async def test_a_ticker_without_history_stays_open(tmp_path: Path) -> None:
    # Its cache was deleted, and Yahoo has no daily history for it any more.
    cache = cache_for(fake(**{"ASML.AS": History([], [], [])}), tmp_path)
    seed(cache, past_call())

    result = await score_decisions(cache)

    assert not result.is_error, result.content
    assert result.structured_content["not_scored"] == [
        {
            "id": 1,
            "ticker": "ASML.AS",
            "horizon_ends": "2026-09-29",
            "reason": "Yahoo has no daily history for ASML.AS",
        }
    ]


@pytest.mark.anyio
async def test_each_ticker_is_updated_once_per_run(tmp_path: Path) -> None:
    provider = fake()
    cache = cache_for(provider, tmp_path)
    seed(cache, past_call(), past_call(), past_call(direction="pass"))

    result = await score_decisions(cache)

    assert len(result.structured_content["scored"]) == 3
    updated = [ticker for ticker, _ in provider.history_calls]
    assert updated.count("ASML.AS") == 1
    assert updated.count("IWDA.AS") == 1
    assert "EURUSD=X" not in updated


@pytest.mark.anyio
async def test_each_ticker_is_read_once_per_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = cache_for(fake(), tmp_path)
    seed(cache, past_call(), past_call(), past_call(direction="pass"))
    reads: list[str] = []
    for name in ("latest", "events"):
        method = getattr(cache, name)

        def spy(ticker: str, *args: Any, method: Any = method) -> Any:
            reads.append(ticker)
            return method(ticker, *args)

        monkeypatch.setattr(cache, name, spy)

    result = await score_decisions(cache)

    assert len(result.structured_content["scored"]) == 3
    # Candles and dividends: one read each for the stock, candles for IWDA.AS.
    assert reads.count("ASML.AS") == 2
    assert reads.count("IWDA.AS") == 1


@pytest.mark.anyio
async def test_a_score_written_by_another_run_counts_as_already_scored(
    tmp_path: Path,
) -> None:
    class RacedJournal(Journal):
        """Another run scores every call between the read and the append."""

        def append_score(self, score: Score) -> Score | None:
            super().append_score(score)
            return None

    cache = cache_for(fake(), tmp_path)
    seed(cache, past_call())
    journal = RacedJournal(journal_of(cache).directory)

    async with Client(
        build_server(cache, journal, RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG)
    ) as client:
        result = await client.call_tool("score_decisions", {})

    assert result.structured_content["scored"] == []
    assert result.structured_content["already_scored"] == 1
    assert len(score_lines(cache)) == 1


@pytest.mark.anyio
async def test_a_call_on_the_benchmark_itself(tmp_path: Path) -> None:
    cache = cache_for(fake(), tmp_path)
    seed(cache, past_call(ticker="IWDA.AS"))

    result = await score_decisions(cache)

    scored = result.structured_content["scored"][0]
    assert scored["return"] == scored["benchmark_return"]
    assert scored["excess_return"] == 0
    assert scored["right"] is False


@pytest.mark.anyio
async def test_the_lists_are_capped(tmp_path: Path) -> None:
    cache = cache_for(fake(), tmp_path)
    seed(cache, *(past_call() for _ in range(51)))

    result = await score_decisions(cache)

    content = result.structured_content
    assert [c["id"] for c in content["scored"]] == list(range(1, 51))
    assert content["note"] == (
        "Showing the first 50 calls scored; 1 more was scored. Read them with "
        'get_decisions(status="scored").'
    )
    assert len(score_lines(cache)) == 51


@pytest.mark.anyio
async def test_the_not_scored_list_is_capped(tmp_path: Path) -> None:
    provider = fake()
    provider.reachable = False
    cache = cache_for(provider, tmp_path)
    seed(cache, *(past_call() for _ in range(52)))

    result = await score_decisions(cache)

    content = result.structured_content
    assert [c["id"] for c in content["not_scored"]] == list(range(1, 51))
    assert "2 more calls weren't scored" in content["note"]


@pytest.mark.anyio
async def test_a_damaged_journal_is_a_tool_error(tmp_path: Path) -> None:
    # @AC11
    cache = cache_for(fake(), tmp_path)
    seed(cache, past_call())
    with journal_of(cache).path.open("ab") as file:
        file.write(b"not json\n")
    before = journal_of(cache).path.read_bytes()

    result = await score_decisions(cache)

    assert result.is_error
    text = result.content[0].text
    assert str(journal_of(cache).path) in text
    assert "line 2" in text
    assert "operator" in text
    assert journal_of(cache).path.read_bytes() == before


@pytest.mark.anyio
async def test_an_empty_journal_scores_nothing(tmp_path: Path) -> None:
    cache = cache_for(fake(), tmp_path)

    result = await score_decisions(cache)

    assert not result.is_error, result.content
    assert result.structured_content["note"] == (
        "No open call's horizon has passed; 0 are running."
    )


def test_the_instructions_say_to_score_at_the_check_in() -> None:
    assert "score_decisions" in server_module.INSTRUCTIONS
    assert "check-in" in server_module.INSTRUCTIONS


@pytest.mark.anyio
@pytest.mark.parametrize(
    "tool", ["get_candles", "get_indicators", "get_trend", "get_support_resistance"]
)
async def test_the_read_tools_take_an_fx_pair(tmp_path: Path, tool: str) -> None:
    # @AC10
    provider = fake()
    cache = cache_for(provider, tmp_path)

    result = await call(cache, {"ticker": "eurusd=x"}, tool)

    assert not result.is_error, result.content
    if tool == "get_candles":
        rows = result.structured_content["rows"]
        last = provider.histories["EURUSD=X"].candles[-1]
        assert rows[-1][0] == last.date.isoformat() == "2026-10-28"
        assert rows[-1][4] == last.close
        assert result.structured_content["exchange"] == "24/5"


# A plan filled on 2026-09-02 and closed on 2026-09-10, with its call still
# running (its horizon ends on 2026-11-26), so only the plan is due.
FILLED = date(2026, 9, 2)
CLOSED = date(2026, 9, 10)


def closed_plan(cache: StockCache, **exit: Any) -> int:
    journal = journal_of(cache)
    (decision,) = seed(cache, decision_draft(plan=buy_plan()))
    journal.append_fill(fill_line(decision.id, session=FILLED))
    journal.append_exit(exit_line(decision.id, session=CLOSED, **exit))
    return decision.id


def plan_score_lines(cache: StockCache) -> list[dict[str, Any]]:
    path = journal_of(cache).path
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    return [line for line in lines if line["kind"] == "plan_score"]


@pytest.mark.anyio
async def test_a_position_closed_at_its_target_is_scored_and_stored(
    tmp_path: Path,
) -> None:
    # @AC1
    provider = fake()
    cache = cache_for(provider, tmp_path)
    closed_plan(cache, reason="target", price=680.0, value=1360.0, pnl=152.8)

    result = await score_decisions(cache)

    assert not result.is_error, result.content
    content = result.structured_content
    plan = buy_plan()
    trade = round(152.8 / 1203.6, 6)
    benchmark = round(
        close_on(provider, "IWDA.AS", CLOSED)
        / close_on(provider, "IWDA.AS", date(2026, 9, 1))
        - 1,
        6,
    )
    assert content["plans_scored"] == [
        {
            "id": 1,
            "ticker": "ASML.AS",
            "fill_session": "2026-09-02",
            "exit_session": "2026-09-10",
            "reason": "target",
            "return": trade,
            "benchmark_return": benchmark,
            "excess_return": round(trade - benchmark, 6),
            "hit": True,
            "realised_r": round(152.8 / plan.risk, 6),
        }
    ]
    assert content["plans_not_scored"] == []
    assert content["plans_already_scored"] == 0
    assert content["scored"] == []
    assert content["running"] == 1
    (line,) = plan_score_lines(cache)
    assert line["decision_id"] == 1
    assert line["return"] == trade
    assert line["hit"] is True
    assert line["benchmark"]["start"]["session"] == "2026-09-01"
    assert line["holding_sessions"] == 7


@pytest.mark.anyio
async def test_a_position_stopped_out_is_a_miss(tmp_path: Path) -> None:
    # @AC2
    cache = cache_for(fake(), tmp_path)
    closed_plan(cache)  # at the 580 stop, pnl -47.2

    result = await score_decisions(cache)

    (scored,) = result.structured_content["plans_scored"]
    assert scored["reason"] == "stop"
    assert scored["hit"] is False
    assert scored["return"] == round(-47.2 / 1203.6, 6)
    assert scored["realised_r"] == round(-47.2 / buy_plan().risk, 6)


@pytest.mark.anyio
async def test_a_position_without_the_benchmark_close_waits(tmp_path: Path) -> None:
    # @AC3
    provider = fake()
    provider.reachable = False
    cache = cache_for(provider, tmp_path)
    closed_plan(cache)
    before = journal_of(cache).path.read_bytes()

    result = await score_decisions(cache)

    assert not result.is_error, result.content
    content = result.structured_content
    assert content["plans_scored"] == []
    assert content["plans_not_scored"] == [
        {
            "id": 1,
            "ticker": "ASML.AS",
            "exit_session": "2026-09-10",
            "reason": "IWDA.AS's close for 2026-09-01 isn't available yet "
            "(the provider is unreachable)",
        }
    ]
    assert journal_of(cache).path.read_bytes() == before

    provider.reachable = True
    later = await score_decisions(cache)

    assert [p["id"] for p in later.structured_content["plans_scored"]] == [1]


@pytest.mark.anyio
async def test_scoring_plans_twice_writes_nothing(tmp_path: Path) -> None:
    # @AC4
    cache = cache_for(fake(), tmp_path)
    closed_plan(cache)
    await score_decisions(cache)
    before = journal_of(cache).path.read_bytes()

    result = await score_decisions(cache)

    content = result.structured_content
    assert content["plans_scored"] == content["plans_not_scored"] == []
    assert content["plans_already_scored"] == 1
    assert journal_of(cache).path.read_bytes() == before


@pytest.mark.anyio
async def test_a_plan_score_written_by_another_run_counts_as_already_scored(
    tmp_path: Path,
) -> None:
    # @AC4
    class RacedJournal(Journal):
        def append_plan_score(self, score: PlanScore) -> PlanScore | None:
            super().append_plan_score(score)
            return None

    cache = cache_for(fake(), tmp_path)
    closed_plan(cache)
    journal = RacedJournal(journal_of(cache).directory)

    async with Client(
        build_server(cache, journal, RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG)
    ) as client:
        result = await client.call_tool("score_decisions", {})

    assert result.structured_content["plans_scored"] == []
    assert result.structured_content["plans_already_scored"] == 1
    assert len(plan_score_lines(cache)) == 1


@pytest.mark.anyio
async def test_waiting_and_open_positions_are_not_scored(tmp_path: Path) -> None:
    provider = fake()
    cache = cache_for(provider, tmp_path)
    seed(cache, decision_draft(plan=buy_plan()), decision_draft(plan=buy_plan()))
    journal_of(cache).append_fill(fill_line(2, session=FILLED))

    result = await score_decisions(cache)

    assert result.structured_content["plans_scored"] == []
    assert plan_score_lines(cache) == []
    assert provider.history_calls == []


@pytest.mark.anyio
async def test_calls_only_score_as_before(tmp_path: Path) -> None:
    # @AC8
    cache = cache_for(fake(), tmp_path)
    seed(cache, past_call())

    result = await score_decisions(cache)

    content = result.structured_content
    assert [c["id"] for c in content["scored"]] == [1]
    assert content["plans_scored"] == content["plans_not_scored"] == []
    assert content["plans_already_scored"] == 0
    assert content["note"] is None


@pytest.mark.anyio
async def test_a_call_and_its_plan_are_both_scored(tmp_path: Path) -> None:
    provider = fake()
    cache = cache_for(provider, tmp_path)
    (decision,) = seed(cache, past_call(plan=buy_plan()))
    journal_of(cache).append_fill(fill_line(decision.id, session=FILLED))
    journal_of(cache).append_exit(exit_line(decision.id, session=CLOSED))

    result = await score_decisions(cache)

    content = result.structured_content
    assert [c["id"] for c in content["scored"]] == [1]
    assert [p["id"] for p in content["plans_scored"]] == [1]
    assert [t for t, _ in provider.history_calls].count("IWDA.AS") == 1


@pytest.mark.anyio
async def test_plans_are_listed_oldest_exit_first_and_capped(tmp_path: Path) -> None:
    cache = cache_for(fake(), tmp_path)
    closed_plan(cache)
    for _ in range(50):
        decision_id = closed_plan(cache)
    journal = journal_of(cache)
    (late,) = seed(cache, decision_draft(plan=buy_plan()))
    journal.append_fill(fill_line(late.id, session=FILLED))
    journal.append_exit(exit_line(late.id, session=date(2026, 9, 3)))

    result = await score_decisions(cache)

    content = result.structured_content
    ids = [p["id"] for p in content["plans_scored"]]
    assert ids == [late.id, *range(1, 50)]
    assert decision_id == 51
    assert "Showing the first 50 plans scored; 2 more were scored." in content["note"]
    assert len(plan_score_lines(cache)) == 52


@pytest.mark.anyio
async def test_a_call_is_scored_once_its_late_close_is_published(
    tmp_path: Path,
) -> None:
    # @AC3
    provider = fake(**{"ASML.AS": without(END)})
    provider.now = TEN_LATER
    cache = cache_for(provider, tmp_path)
    seed(cache, past_call())
    assert (await score_decisions(cache)).structured_content["scored"] == []

    provider.histories["ASML.AS"] = history(sessions("XAMS", 70))
    content = (await score_decisions(cache)).structured_content

    (scored,) = content["scored"]
    start, end = (close_on(provider, "ASML.AS", day) for day in (START, END))
    assert scored["return"] == round(end / start - 1, 6)
    assert content["note"] is None


@pytest.mark.anyio
async def test_a_close_never_published_scores_on_the_one_before_and_is_named(
    tmp_path: Path,
) -> None:
    # @AC6 @AC7
    provider = fake(**{"ASML.AS": without(END), "IWDA.AS": without(END, 50.0)})
    provider.now = ELEVEN_LATER
    cache = cache_for(provider, tmp_path)
    seed(cache, past_call())

    content = (await score_decisions(cache)).structured_content

    (scored,) = content["scored"]
    before = date(2026, 9, 28)
    for ticker, field in (("ASML.AS", "return"), ("IWDA.AS", "benchmark_return")):
        start, end = (close_on(provider, ticker, day) for day in (START, before))
        assert scored[field] == round(end / start - 1, 6)
    assert content["note"] == (
        "Never published by the provider, so treated as days without trading "
        "(the last close before them counts): ASML.AS 2026-09-29; IWDA.AS 2026-09-29."
    )


@pytest.mark.anyio
async def test_an_old_missing_close_waits_while_the_provider_is_unreachable(
    tmp_path: Path,
) -> None:
    # @AC4: it may have been published since the last answer.
    provider = fake(**{"ASML.AS": without(END)})
    provider.now = datetime(2026, 9, 30, 21, 0, tzinfo=UTC)
    cache = cache_for(provider, tmp_path)
    for ticker in ("ASML.AS", "IWDA.AS"):
        cache.update(ticker)
    provider.now, provider.reachable = ELEVEN_LATER, False
    seed(cache, past_call())

    content = (await score_decisions(cache)).structured_content

    assert content["scored"] == []
    assert content["not_scored"][0]["reason"] == (
        "ASML.AS's close for 2026-09-29 isn't available yet "
        "(the provider is unreachable)"
    )


@pytest.mark.anyio
async def test_a_closed_plan_is_scored_past_an_unpublished_benchmark_close(
    tmp_path: Path,
) -> None:
    # @AC6 @AC7
    provider = fake(**{"IWDA.AS": without(date(2026, 9, 10), 50.0)})
    cache = cache_for(provider, tmp_path)
    closed_plan(cache)  # Out on 2026-09-10

    content = (await score_decisions(cache)).structured_content

    assert [plan["id"] for plan in content["plans_scored"]] == [1]
    assert content["note"].endswith("IWDA.AS 2026-09-10.")


class FailingJournal(Journal):
    """The disk is full once `scores_left` scores are stored."""

    scores_left = 0

    def append_score(self, score: Score) -> Score | None:
        self._use_one()
        return super().append_score(score)

    def append_plan_score(self, score: PlanScore) -> PlanScore | None:
        self._use_one()
        return super().append_plan_score(score)

    def _use_one(self) -> None:
        if not self.scores_left:
            raise OSError("disk full")
        self.scores_left -= 1


async def score_on(cache: StockCache, journal: Journal) -> Any:
    server = build_server(cache, journal, RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG)
    async with Client(server) as client:
        return await client.call_tool("score_decisions", {})


@pytest.fixture
def log() -> Iterator[list[str]]:
    """The run's own log lines from INFO up, as `LEVEL message`."""
    lines: list[str] = []
    sink = logger.add(
        lambda message: lines.append(message.rstrip("\n")),
        format="{level} {message}",
        level="INFO",
        filter=lambda record: record["message"].startswith("score_decisions"),
    )
    yield lines
    logger.remove(sink)


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["call", "plan"])
async def test_a_score_that_cant_be_stored_is_a_tool_error(
    tmp_path: Path, log: list[str], kind: str
) -> None:
    # @AC3
    cache = cache_for(fake(), tmp_path)
    if kind == "call":
        seed(cache, past_call())
    else:
        closed_plan(cache)
    journal = FailingJournal(journal_of(cache).directory)

    result = await score_on(cache, journal)

    assert result.is_error
    assert result.content[0].text.endswith(
        f"The journal at {journal.path} can't be read or written: disk full. "
        "Scores stored before this call stay stored. The operator must fix the "
        "file; the server never rewrites it."
    )
    assert log == ["ERROR score_decisions #1: disk full"]


@pytest.mark.anyio
async def test_calls_stored_before_a_failing_plan_stay_stored(tmp_path: Path) -> None:
    # @AC2: calls first, then plans.
    cache = cache_for(fake(), tmp_path)
    closed_plan(cache)
    seed(cache, past_call())
    journal = FailingJournal(journal_of(cache).directory)
    journal.scores_left = 1

    result = await score_on(cache, journal)

    assert result.is_error
    assert [line["decision_id"] for line in score_lines(cache)] == [2]
    assert plan_score_lines(cache) == []


@pytest.mark.anyio
async def test_a_mixed_run_writes_and_logs_calls_then_plans(
    tmp_path: Path, log: list[str]
) -> None:
    # @AC1 @AC2: #1 and #2 have closed plans, #2's the oldest; #3 can't be
    # scored; #4 and #5 are due.
    cache = cache_for(fake(), tmp_path)
    closed_plan(cache)
    seed(cache, decision_draft(plan=buy_plan()))
    journal = journal_of(cache)
    journal.append_fill(fill_line(2, session=FILLED))
    journal.append_exit(exit_line(2, session=date(2026, 9, 9)))
    seed(cache, past_call(ticker="XYZ.AS"), past_call(), past_call())

    content = (await score_decisions(cache)).structured_content

    lines = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert [
        (line["kind"], line["decision_id"])
        for line in lines
        if line["kind"] in ("score", "plan_score")
    ] == [("score", 4), ("score", 5), ("plan_score", 2), ("plan_score", 1)]
    assert [c["id"] for c in content["scored"]] == [4, 5]
    assert [c["id"] for c in content["not_scored"]] == [3]
    assert [p["id"] for p in content["plans_scored"]] == [2, 1]
    assert content["running"] == 2
    assert log == [
        "WARNING score_decisions #3 XYZ.AS: Yahoo no longer lists XYZ.AS",
        (
            "INFO score_decisions: 2 scored, 1 not scored, 2 running, 0 already "
            "scored; plans: 2 scored, 0 not scored, 0 already scored"
        ),
    ]


@pytest.mark.anyio
async def test_a_plan_waits_when_the_benchmark_is_no_longer_listed(
    tmp_path: Path, log: list[str]
) -> None:
    # @AC3
    provider = fake()
    del provider.histories["IWDA.AS"], provider.listings["IWDA.AS"]
    cache = cache_for(provider, tmp_path)
    closed_plan(cache)

    content = (await score_decisions(cache)).structured_content

    assert content["plans_not_scored"] == [
        {
            "id": 1,
            "ticker": "ASML.AS",
            "exit_session": "2026-09-10",
            "reason": "Yahoo no longer lists IWDA.AS",
        }
    ]
    assert log[0] == "WARNING score_decisions plan #1: Yahoo no longer lists IWDA.AS"


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["call", "plan"])
async def test_a_score_another_run_stored_still_names_the_close_carried(
    tmp_path: Path, kind: str
) -> None:
    # @AC1
    class RacedJournal(Journal):
        def append_score(self, score: Score) -> Score | None:
            super().append_score(score)
            return None

        def append_plan_score(self, score: PlanScore) -> PlanScore | None:
            super().append_plan_score(score)
            return None

    missing = END if kind == "call" else CLOSED
    cache = cache_for(fake(**{"IWDA.AS": without(missing, 50.0)}), tmp_path)
    if kind == "call":
        seed(cache, past_call())
    else:
        closed_plan(cache)

    result = await score_on(cache, RacedJournal(journal_of(cache).directory))

    content = result.structured_content
    assert content["scored"] == content["plans_scored"] == []
    assert content["already_scored"] + content["plans_already_scored"] == 1
    assert content["note"].endswith(f"IWDA.AS {missing.isoformat()}.")
