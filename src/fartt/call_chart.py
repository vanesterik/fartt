"""
A recorded call as its chart shows it, without I/O: which sessions are drawn,
the plan's prices and its fill and exit on the scale of the cached candles, and
what to tell about them.
"""

from collections.abc import Container, Sequence
from datetime import date
from typing import NamedTuple

from pydantic import BaseModel, Field

from fartt.data import Candle, Split
from fartt.fundamentals import split_factor
from fartt.journal import Decision, Direction, ExitReason
from fartt.positions import Position, PositionState
from fartt.scoring import PRICE_DECIMALS
from fartt.visualization.candlestick_chart import CallMarks, Mark, PlanLines

# Sessions drawn before the call when the sessions asked for don't reach it.
LEAD_SESSIONS = 20


class ChartFill(BaseModel):
    session: date = Field(description="The session it happened on.")
    price: float = Field(description="Its price as drawn, split-adjusted.")


class ChartExit(ChartFill):
    reason: ExitReason = Field(description="stop, target or horizon.")


class ChartCall(BaseModel):
    """A recorded call, with its prices as drawn: on the split-adjusted scale."""

    id: int = Field(description="The call's id, as get_decisions shows it.")
    direction: Direction = Field(description="buy or pass.")
    decision_session: date = Field(
        description="The session the call was made on, marked by the dotted line."
    )
    horizon_ends: date = Field(description="The session the call's horizon ends on.")
    state: PositionState | None = Field(
        description=(
            "The plan's paper position as last settled: waiting, open, closed or "
            "expired; null for a pass."
        )
    )
    entry: float | None = Field(description="The plan's entry; null without a plan.")
    stop: float | None = Field(description="The plan's stop; null without a plan.")
    target: float | None = Field(description="The plan's target; null without a plan.")
    fill: ChartFill | None = Field(description="The fill; null until filled.")
    exit: ChartExit | None = Field(description="The exit; null until closed.")


class CallWindow(NamedTuple):
    """The candles up to the chart's last session, and how many are drawn."""

    candles: list[Candle]
    sessions: int


def call_window(
    decision: Decision, candles: Sequence[Candle], count: int
) -> CallWindow | None:
    """
    The last `count` sessions up to the call's horizon, or from LEAD_SESSIONS
    before the call when those don't reach it. None when the call's session has
    no candle.
    """
    until = [c for c in candles if c.date <= decision.horizon_ends]
    days = [c.date for c in until]
    if decision.decision_session not in days:
        return None
    called = days.index(decision.decision_session)
    if called < len(until) - count:
        count = len(until) - max(called - LEAD_SESSIONS, 0)
    return CallWindow(until, count)


def chart_call(
    decision: Decision, position: Position | None, splits: Sequence[Split]
) -> ChartCall:
    """The call with every price divided by the splits after its session."""

    def drawn(price: float, session: date) -> float:
        return round(price / split_factor(splits, session), PRICE_DECIMALS)

    plan = decision.plan
    fill = position.fill if position else None
    exit = position.exit if position else None
    return ChartCall(
        id=decision.id,
        direction=decision.direction,
        decision_session=decision.decision_session,
        horizon_ends=decision.horizon_ends,
        state=position.state if position else None,
        entry=drawn(plan.entry, plan.based_on) if plan else None,
        stop=drawn(plan.stop, plan.based_on) if plan else None,
        target=drawn(plan.target, plan.based_on) if plan else None,
        fill=ChartFill(session=fill.session, price=drawn(fill.price, fill.session))
        if fill
        else None,
        exit=ChartExit(
            session=exit.session,
            price=drawn(exit.price, exit.session),
            reason=exit.reason,
        )
        if exit
        else None,
    )


def call_marks(call: ChartCall, days: Container[date]) -> CallMarks:
    """What to draw of `call`; a fill or exit outside the drawn `days` is left out."""
    plan = None
    if call.target is not None and call.entry is not None and call.stop is not None:
        plan = PlanLines(call.target, call.entry, call.stop)
    fill, exit = (
        Mark(leg.session, leg.price) if leg and leg.session in days else None
        for leg in (call.fill, call.exit)
    )
    reason = call.exit.reason if call.exit else ""
    return CallMarks(call.decision_session, plan, fill, exit, reason)


def call_notes(
    decision: Decision,
    position: Position | None,
    splits: Sequence[Split],
    days: Container[date],
) -> list[str]:
    """
    What the chart can't show of the plan: its state, a fill or exit outside the
    drawn `days`, and a later split.
    """
    plan = decision.plan
    if plan is None or position is None:
        return []
    notes: list[str] = []
    if position.expiry is not None:
        notes.append(
            f"The order expired unfilled on {position.expiry.session.isoformat()}."
        )
    elif position.exit is None:
        notes.append(
            f"The plan is {position.state} as last settled; settle_positions "
            "brings it up to date."
        )
    legs = (("fill", position.fill), ("exit", position.exit))
    notes += [
        f"The {name} on {leg.session.isoformat()} isn't drawn: that session isn't "
        "cached."
        for name, leg in legs
        if leg is not None and leg.session not in days
    ]
    later = sorted(s for s in splits if s.date > plan.based_on)
    if later:
        recorded = [
            f"entry {plan.entry:g}",
            f"stop {plan.stop:g}",
            f"target {plan.target:g}",
        ]
        for name, leg in legs:
            if leg is not None and later[-1].date > leg.session:
                recorded.append(f"{name} {leg.price:g}")
        happened = " and ".join(
            f"{s.ratio:g}-for-1 on {s.date.isoformat()}" for s in later
        )
        notes.append(
            f"{decision.ticker} split {happened}, after the plan was made: the "
            f"recorded {', '.join(recorded)} are drawn split-adjusted."
        )
    return notes
