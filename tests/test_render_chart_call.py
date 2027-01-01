"""render_chart(decision=...): a recorded call on its stock's chart."""

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from fartt.data import History, Split, session_after
from fartt.journal import Journal
from fartt.server import server as server_module
from fartt.visualization.candlestick_chart import CallMarks, Mark, PlanLines
from tests.fakes import (
    FakeProvider,
    buy_plan,
    decision_draft,
    exit_line,
    expiry_line,
    fill_line,
)
from tests.test_render_chart import answer, call, levels, short
from tests.test_server import oscillating_provider, sessions

DAYS = sessions("XAMS", 600)  # Up to 2026-10-29, AFTER_CLOSE's session
CALLED = DAYS[-31]  # Its close is 100; the horizon ends 20 sessions later
HORIZON = DAYS[-11]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def record(assets_dir: Path, **changes: Any) -> Journal:
    """Call 1, a buy on CALLED's close: entry 99, stop 94, target 112."""
    plan = buy_plan(
        based_on=CALLED, last_close=100.0, atr=3.0, entry=99.0, stop=94.0, target=112.0
    )
    journal = Journal(assets_dir / "journal")
    fields: dict[str, Any] = {
        "decision_session": CALLED,
        "close": 100.0,
        "horizon_ends": HORIZON,
        "plan": plan,
    }
    journal.append(decision_draft(**(fields | changes)))
    return journal


async def draw(fake: FakeProvider, assets_dir: Path, **arguments: Any) -> Any:
    return await call(fake, assets_dir, **({"ticker": None, "decision": 1} | arguments))


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """The arguments of every chart drawn."""
    given: list[tuple[Any, ...]] = []
    original = server_module.draw_candlestick_chart

    def spy(*arguments: Any) -> bytes:
        given.append(arguments)
        return original(*arguments)

    monkeypatch.setattr(server_module, "draw_candlestick_chart", spy)
    return given


@pytest.mark.anyio
async def test_a_closed_call_is_drawn_and_returned(
    tmp_path: Path, drawn: list[tuple[Any, ...]]
) -> None:
    # @AC1 @AC2 @AC4 @AC5
    fake = oscillating_provider()
    await call(fake, tmp_path)
    own = tmp_path / "charts" / "ASML.AS.png"
    before = own.read_bytes()
    journal = record(tmp_path)
    journal.append_fill(fill_line(1, session=DAYS[-29], price=99.0))
    journal.append_exit(exit_line(1, session=DAYS[-20], price=112.0, reason="target"))
    stored = journal.path.read_bytes()

    result = await draw(fake, tmp_path)
    facts = answer(result)

    path = tmp_path / "charts" / "ASML.AS-call-1.png"
    assert facts["path"] == str(path)
    assert [block.type for block in result.content] == ["text", "image"]
    assert path.exists() and own.read_bytes() == before
    assert journal.path.read_bytes() == stored
    assert (facts["sessions"], facts["end"]) == (120, HORIZON.isoformat())
    assert facts["call"] == {
        "id": 1,
        "direction": "buy",
        "decision_session": CALLED.isoformat(),
        "horizon_ends": HORIZON.isoformat(),
        "state": "closed",
        "entry": 99.0,
        "stop": 94.0,
        "target": 112.0,
        "fill": {"session": DAYS[-29].isoformat(), "price": 99.0},
        "exit": {"session": DAYS[-20].isoformat(), "price": 112.0, "reason": "target"},
    }
    candles, count, _, title, _, marks, _ = drawn[-1]
    assert (candles[-1].date, count) == (HORIZON, 120)
    assert facts["close"] == candles[-1].close
    assert title == f"ASML.AS · call 1 · buy · {CALLED.isoformat()}"
    assert marks == CallMarks(
        CALLED,
        PlanLines(112.0, 99.0, 94.0),
        Mark(DAYS[-29], 99.0),
        Mark(DAYS[-20], 112.0),
        "target",
    )


@pytest.mark.anyio
async def test_the_zones_are_those_at_the_call(tmp_path: Path) -> None:
    # @AC3
    record(tmp_path)
    fake = oscillating_provider()
    # After the call price leaves the range, which moves today's zones.
    candles = fake.histories["ASML.AS"].candles
    candles[-30:] = [
        c._replace(open=200.0, high=201.0, low=199.0, close=200.0)
        for c in candles[-30:]
    ]
    facts = answer(await draw(fake, tmp_path))
    today = await levels(fake, tmp_path)

    early = tmp_path / "early"
    at_call = oscillating_provider(now=fake.now - timedelta(days=42))
    assert DAYS[-31] == (at_call.now).date()
    then = await levels(at_call, early)
    assert facts["zones_as_of"] == then["based_on"] == CALLED.isoformat()
    assert facts["support"] == short(then["support"]) != short(today["support"])
    assert facts["resistance"] == short(then["resistance"]) != []


@pytest.mark.anyio
async def test_the_averages_are_as_of_the_charts_last_session(tmp_path: Path) -> None:
    # @AC4
    record(tmp_path)
    facts = answer(await draw(oscillating_provider(), tmp_path))
    at_end = oscillating_provider(now=oscillating_provider().now - timedelta(days=14))
    result = await call(at_end, tmp_path / "end", "get_indicators")
    content = result.structured_content
    assert facts["end"] == content["based_on"]
    for name in ("sma_20", "sma_50", "sma_200"):
        assert facts[name] == content[name]["value"]
    assert facts["rsi"] == content["rsi"]["value"]
    assert facts["macd"].items() <= content["macd"].items()


@pytest.mark.anyio
async def test_a_small_count_is_widened_to_the_call(tmp_path: Path) -> None:
    # @AC4
    record(tmp_path)
    facts = answer(await draw(oscillating_provider(), tmp_path, count=20))
    assert facts["sessions"] == 41
    assert facts["start"] == DAYS[-51].isoformat()
    assert facts["note"].startswith(
        "The last 20 sessions don't reach the call, so the chart starts up to 20 "
        "sessions before it."
    )


@pytest.mark.anyio
async def test_a_running_call_ends_at_the_newest_closed_session(tmp_path: Path) -> None:
    # @AC4 @AC5
    record(
        tmp_path,
        horizon=40,
        horizon_ends=session_after("XAMS", CALLED, 40),
    )
    facts = answer(await draw(oscillating_provider(), tmp_path))
    assert (facts["end"], facts["is_current"]) == (DAYS[-1].isoformat(), True)
    assert facts["call"]["state"] == "waiting"
    assert "The plan is waiting as last settled" in facts["note"]


@pytest.mark.anyio
async def test_a_finished_call_isnt_stale_for_lack_of_newer_sessions(
    tmp_path: Path, drawn: list[tuple[Any, ...]]
) -> None:
    # @AC4
    record(tmp_path)
    fake = oscillating_provider()
    now = fake.now
    for days, current in ((14, True), (15, False)):
        folder = tmp_path / str(days)
        record(folder)
        fake.reachable, fake.now = True, now - timedelta(days=days)
        await call(fake, folder)
        fake.reachable, fake.now = False, now
        facts = answer(await draw(fake, folder))
        assert facts["is_current"] is current
        assert (facts["warning"] is None) is current
        assert drawn[-1][3].endswith(" [STALE]") is not current


@pytest.mark.anyio
async def test_an_expired_plan_has_no_marks(
    tmp_path: Path, drawn: list[tuple[Any, ...]]
) -> None:
    # @AC5
    journal = record(tmp_path)
    journal.append_expiry(expiry_line(1, session=DAYS[-26]))
    facts = answer(await draw(oscillating_provider(), tmp_path))
    assert facts["call"]["state"] == "expired"
    assert (facts["call"]["fill"], facts["call"]["exit"]) == (None, None)
    assert f"expired unfilled on {DAYS[-26].isoformat()}" in facts["note"]
    marks = drawn[-1][5]
    assert marks.plan is not None
    assert (marks.fill, marks.exit) == (None, None)


@pytest.mark.anyio
async def test_a_pass_marks_only_its_session(
    tmp_path: Path, drawn: list[tuple[Any, ...]]
) -> None:
    # @AC6
    record(tmp_path, direction="pass", plan=None)
    facts = answer(await draw(oscillating_provider(), tmp_path))
    assert drawn[-1][5] == CallMarks(CALLED)
    assert facts["call"]["state"] is None
    assert [facts["call"][k] for k in ("entry", "stop", "target")] == [None] * 3
    assert facts["support"] != []


@pytest.mark.anyio
async def test_a_later_split_rescales_the_plan_with_the_candles(
    tmp_path: Path, drawn: list[tuple[Any, ...]]
) -> None:
    # @AC7
    journal = record(tmp_path)
    journal.append_fill(fill_line(1, session=DAYS[-29], price=99.0))
    fake = oscillating_provider()
    whole = fake.histories["ASML.AS"]
    halved = [
        c._replace(open=c.open / 2, high=c.high / 2, low=c.low / 2, close=c.close / 2)
        for c in whole.candles
    ]
    fake.histories["ASML.AS"] = History(halved, [], [Split(DAYS[-15], 2.0)])
    facts = answer(await draw(fake, tmp_path))
    drawn_call = facts["call"]
    assert [drawn_call[k] for k in ("entry", "stop", "target")] == [49.5, 47.0, 56.0]
    assert drawn_call["fill"]["price"] == 49.5
    assert drawn[-1][5].plan == PlanLines(56.0, 49.5, 47.0)
    assert (
        f"ASML.AS split 2-for-1 on {DAYS[-15].isoformat()}, after the plan was made: "
        "the recorded entry 99, stop 94, target 112, fill 99 are drawn split-adjusted."
    ) in facts["note"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"decision": 2}, "No call has id 2; ids run from 1 to 1. get_decisions lists"),
        ({"decision": 0}, "No call has id 0"),
        ({"ticker": "ASML.AS"}, "Give either ticker or decision, not both"),
        ({"decision": None}, "Give either ticker, for a stock's chart, or decision"),
        ({"decision": None, "ticker": " "}, "Give either ticker, for a stock's chart"),
    ],
)
async def test_a_request_that_names_no_one_chart_is_refused(
    tmp_path: Path, arguments: dict[str, Any], message: str
) -> None:
    # @AC8
    record(tmp_path)
    fake = oscillating_provider()
    result = await draw(fake, tmp_path, **arguments)
    assert result.is_error
    assert message in result.content[0].text
    assert fake.history_calls == []
    assert not (tmp_path / "charts").exists()


@pytest.mark.anyio
async def test_a_damaged_journal_fails_as_get_decisions_does(tmp_path: Path) -> None:
    # @AC8
    record(tmp_path).path.write_text("not json\n")
    fake = oscillating_provider()
    chart = await draw(fake, tmp_path)
    decisions = await call(fake, tmp_path, "get_decisions", ticker=None)
    assert chart.is_error and decisions.is_error
    assert chart.content[0].text.replace("render_chart", "get_decisions") == (
        decisions.content[0].text
    )
    assert not (tmp_path / "charts").exists()


@pytest.mark.anyio
async def test_a_call_whose_session_isnt_cached_is_refused(tmp_path: Path) -> None:
    record(tmp_path)
    fake = oscillating_provider()
    del fake.histories["ASML.AS"].candles[-31]
    result = await draw(fake, tmp_path)
    assert result.is_error
    assert f"no session {CALLED.isoformat()}" in result.content[0].text
    assert not (tmp_path / "charts").exists()
