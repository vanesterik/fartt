from datetime import date
from typing import Any

import pytest

from fartt.call_chart import (
    ChartExit,
    ChartFill,
    call_marks,
    call_notes,
    call_window,
    chart_call,
)
from fartt.data import Candle, Split, sessions_in_range
from fartt.journal import Decision
from fartt.positions import Position
from fartt.visualization.candlestick_chart import CallMarks, Mark, PlanLines
from tests.fakes import (
    buy_plan,
    decision_draft,
    exit_line,
    expiry_line,
    fill_line,
    stock_candle,
)

CALLED, HORIZON = date(2026, 10, 29), date(2026, 11, 26)


def decision(**changes: Any) -> Decision:
    """Call 7 on ASML.AS: entry 600, stop 580, target 680, made on CALLED."""
    draft = decision_draft(**({"plan": buy_plan()} | changes))
    return Decision(id=7, **dict(draft))


def candles(start: date, end: date) -> list[Candle]:
    return [stock_candle(day, 600.0) for day in sessions_in_range("XAMS", start, end)]


WAITING = Position(state="waiting", fill=None, exit=None, expiry=None)
OPEN = Position(state="open", fill=fill_line(7), exit=None, expiry=None)
CLOSED = Position(state="closed", fill=fill_line(7), exit=exit_line(7), expiry=None)
EXPIRED = Position(state="expired", fill=None, exit=None, expiry=expiry_line(7))
DAYS = {date(2026, 10, 30), date(2026, 11, 2)}


def test_the_window_ends_at_the_horizon() -> None:
    # @AC4
    window = call_window(decision(), candles(date(2026, 6, 1), date(2026, 12, 15)), 120)
    assert window is not None
    assert (window.candles[-1].date, window.sessions) == (HORIZON, 120)


@pytest.mark.parametrize(("count", "sessions"), [(21, 21), (20, 41)])
def test_a_window_that_misses_the_call_starts_20_sessions_before_it(
    count: int, sessions: int
) -> None:
    # @AC4
    window = call_window(decision(), candles(date(2026, 6, 1), HORIZON), count)
    assert window is not None
    assert window.sessions == sessions
    days = [c.date for c in window.candles[-sessions:]]
    assert days.index(CALLED) == (0 if count == 21 else 20)


def test_a_call_near_the_first_candle_starts_there() -> None:
    # @AC4
    cached = candles(date(2026, 10, 27), HORIZON)
    window = call_window(decision(), cached, 20)
    assert window is not None
    assert window.sessions == len(cached) == 23


def test_a_call_whose_session_has_no_candle_has_no_window() -> None:
    assert call_window(decision(), candles(date(2026, 10, 30), HORIZON), 20) is None
    assert (
        call_window(decision(), candles(date(2026, 6, 1), date(2026, 10, 28)), 20)
        is None
    )


def test_a_closed_call_has_its_recorded_prices() -> None:
    # @AC5
    call = chart_call(decision(), CLOSED, [])
    assert (call.id, call.direction, call.state) == (7, "buy", "closed")
    assert (call.decision_session, call.horizon_ends) == (CALLED, HORIZON)
    assert (call.entry, call.stop, call.target) == (600.0, 580.0, 680.0)
    assert call.fill == ChartFill(session=date(2026, 10, 30), price=600.0)
    assert call.exit == ChartExit(session=date(2026, 11, 2), price=580.0, reason="stop")


def test_a_pass_has_no_plan() -> None:
    # @AC6
    passed = decision(direction="pass", plan=None)
    call = chart_call(passed, None, [Split(date(2026, 11, 2), 2.0)])
    assert (call.direction, call.state, call.fill, call.exit) == (
        "pass", None, None, None,
    )  # fmt: skip
    assert (call.entry, call.stop, call.target) == (None, None, None)
    assert call_marks(call, DAYS) == CallMarks(CALLED)
    assert call_notes(passed, None, [Split(date(2026, 11, 2), 2.0)], DAYS) == []


def test_only_splits_after_a_prices_session_rescale_it() -> None:
    # @AC7
    splits = [
        Split(CALLED, 3.0),  # Before the plan: its prices are after it
        Split(date(2026, 10, 30), 2.0),  # Before the fill
        Split(date(2026, 11, 2), 5.0),  # Between the fill and the exit
    ]
    call = chart_call(decision(), CLOSED, splits)
    assert (call.entry, call.stop, call.target) == (60.0, 58.0, 68.0)
    assert call.fill is not None and call.fill.price == 120.0
    assert call.exit is not None and call.exit.price == 580.0
    assert call_notes(decision(), CLOSED, splits, DAYS) == [
        (
            "ASML.AS split 2-for-1 on 2026-10-30 and 5-for-1 on 2026-11-02, after the "
            "plan was made: the recorded entry 600, stop 580, target 680, fill 600 are "
            "drawn split-adjusted."
        )
    ]


def test_marks_outside_the_drawn_sessions_are_left_out_and_noted() -> None:
    call = chart_call(decision(), CLOSED, [])
    assert call_marks(call, DAYS) == CallMarks(
        CALLED,
        PlanLines(680.0, 600.0, 580.0),
        Mark(date(2026, 10, 30), 600.0),
        Mark(date(2026, 11, 2), 580.0),
        "stop",
    )
    only_fill = {date(2026, 10, 30)}
    assert call_marks(call, only_fill).exit is None
    assert call_notes(decision(), CLOSED, [], only_fill) == [
        "The exit on 2026-11-02 isn't drawn: that session isn't cached."
    ]


@pytest.mark.parametrize(
    ("position", "notes"),
    [
        (WAITING, ["The plan is waiting as last settled; settle_positions brings it up to date."]),
        (OPEN, ["The plan is open as last settled; settle_positions brings it up to date."]),
        (CLOSED, []),
        (EXPIRED, ["The order expired unfilled on 2026-11-05."]),
    ],
)  # fmt: skip
def test_the_note_says_how_the_plan_stands(
    position: Position, notes: list[str]
) -> None:
    # @AC5
    assert call_notes(decision(), position, [], DAYS) == notes
