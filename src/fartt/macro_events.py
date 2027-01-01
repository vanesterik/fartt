"""
The macro events in the window a new plan's order could fill in, as pure
functions over the operator's list (`events_config.py`).

The window runs from now to the end of the day of the `VALID_FOR`-th session
that opens after now on the stock's exchange: the sessions an order recorded
now could fill in. Events are named, never weighed.

"""

from datetime import date, datetime
from typing import Annotated
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from fartt.data import (
    exchange_date,
    exchange_time,
    next_session_to_open,
    session_after,
)
from fartt.events_config import (
    EVENT_KINDS,
    EventKind,
    EventsConfig,
    EventsConfigError,
    KindSchedule,
)
from fartt.market_regime import MarketName
from fartt.procedure import VALID_FOR

# How old a kind's check may be before the operator is reminded.
CHECK_DAYS = 30


class EventWindow(BaseModel):
    first: date = Field(description="The first session a new order could fill in.")
    last: date = Field(
        description="The last such session; the window runs to the end of its day."
    )
    sessions: int = Field(description="How many sessions the window holds.")


class MacroEvent(BaseModel):
    kind: EventKind = Field(description="The kind of event.")
    name: str = Field(description="What it is.")
    market: MarketName = Field(description="The market it belongs to: us or europe.")
    date: Annotated[date, Field(description="Its date, in the exchange's time zone.")]
    time: str = Field(description="Its time, HH:MM in the exchange's time zone.")


class UnknownKind(BaseModel):
    kind: EventKind = Field(description="The kind of event.")
    reason: str = Field(description="Why it can't be answered for.")


class MacroEvents(BaseModel):
    window: EventWindow = Field(
        description=(
            "From now to the end of the day of the last session a new order "
            "could fill in."
        )
    )
    events: list[MacroEvent] | None = Field(
        description=(
            "The events in the window, earliest first; empty when none is "
            "scheduled, null when it can't be ruled out that one is."
        )
    )
    unknown: list[UnknownKind] = Field(
        description="The kinds whose events aren't known for the whole window."
    )
    warning: str | None = Field(
        description="The kinds whose dates need a check, one line each; else null."
    )
    note: str | None = Field(
        description="That nothing is scheduled, or why events is null."
    )


def _window(exchange: str, now: datetime) -> EventWindow:
    first = next_session_to_open(exchange, now)
    return EventWindow(
        first=first,
        last=session_after(exchange, first, VALID_FOR - 1),
        sessions=VALID_FOR,
    )


def _events_in(
    config: EventsConfig, exchange: str, now: datetime, last: date
) -> list[MacroEvent]:
    found: list[tuple[datetime, MacroEvent]] = []
    for kind, schedule in config.by_kind().items():
        zone = ZoneInfo(schedule.time_zone)
        for day in schedule.dates:
            moment = datetime.combine(day, schedule.time, zone)
            if moment < now:
                continue
            local = exchange_time(exchange, moment)
            if local.date() > last:
                continue
            event = MacroEvent(
                kind=kind,
                name=schedule.name,
                market=schedule.market,
                date=local.date(),
                time=f"{local:%H:%M}",
            )
            found.append((moment, event))
    return [event for _, event in sorted(found, key=lambda pair: pair[0])]


def _warning(config: EventsConfig, today: date) -> str | None:
    lines: list[str] = []
    for schedule in config.by_kind().values():
        days = (today - schedule.checked).days
        if days > CHECK_DAYS:
            lines.append(
                f"{schedule.name}: last checked {days} days ago. "
                f"Compare its dates with {schedule.page}"
            )
        # One day ahead is allowed: New York can still be on the day before.
        elif days < -1:
            lines.append(
                f"{schedule.name}: its checked date, "
                f"{schedule.checked.isoformat()}, is in the future. "
                f"Compare its dates with {schedule.page}"
            )
    return "\n".join(lines) or None


def calculate_macro_events(
    config: EventsConfig, exchange: str, now: datetime
) -> MacroEvents:
    """
    The events of `config` in the window on `exchange` at `now`, with the kinds
    whose dates end too early and those that need a check.

    """
    window = _window(exchange, now)
    last = window.last.isoformat()
    events: list[MacroEvent] | None = _events_in(config, exchange, now, window.last)
    short: dict[EventKind, KindSchedule] = {
        kind: schedule
        for kind, schedule in config.by_kind().items()
        if schedule.through < window.last
    }
    unknown = [
        UnknownKind(
            kind=kind,
            reason=(
                f"The dates are complete up to {schedule.through.isoformat()} "
                f"only, and the window ends on {last}."
            ),
        )
        for kind, schedule in short.items()
    ]
    note = None
    if not events and short:
        events = None
        names = ", ".join(schedule.name for schedule in short.values())
        note = (
            f"No event is listed in the window, but {names} can't be ruled out: "
            "the dates end too early."
        )
    elif not events:
        note = f"None of the listed kinds of event is scheduled up to {last}."
    return MacroEvents(
        window=window,
        events=events,
        unknown=unknown,
        warning=_warning(config, exchange_date(exchange, now)),
        note=note,
    )


def without_events(
    error: EventsConfigError, exchange: str, now: datetime
) -> MacroEvents:
    """The answer when the list can't be used: every kind unknown, and why."""
    return MacroEvents(
        window=_window(exchange, now),
        events=None,
        unknown=[
            UnknownKind(kind=kind, reason="The events list can't be used.")
            for kind in EVENT_KINDS
        ],
        warning=None,
        note=str(error),
    )
