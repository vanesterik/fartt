"""
The operator's list of scheduled macro events, read from `events.toml` in the
assets folder.

As with `risk.toml` and `market.toml`, the file holds every value and the code
no defaults: `load_events_config` raises an `EventsConfigError` listing every
problem. Unlike them it's read on every call of `get_macro_events`, and a list
that can't be used never stops the server: nothing is sized or refused on the
strength of an event.

"""

from collections.abc import Mapping
from datetime import date, time
from pathlib import Path
from typing import Annotated, Any, Literal, cast, get_args
from zoneinfo import ZoneInfo

from pydantic import AfterValidator, BaseModel, Field, ValidationError

from fartt.config_file import STRICT, ConfigFileError, read_toml, value_problem
from fartt.market_regime import MarketName

EVENTS_FILE = "events.toml"

EventKind = Literal["fed_rate_decision", "ecb_rate_decision", "us_cpi", "us_jobs"]
EVENT_KINDS: tuple[EventKind, ...] = get_args(EventKind)


def _time_zone(value: str) -> str:
    try:
        ZoneInfo(value)
    except (KeyError, ValueError, OSError) as error:
        raise ValueError("not a known time zone") from error
    return value


Text = Annotated[str, Field(min_length=1)]


class KindSchedule(BaseModel):
    """One kind of event: what it is, when in the day, and on which days."""

    model_config = STRICT

    name: Text
    market: MarketName
    time: time  # local to `time_zone`
    time_zone: Annotated[str, AfterValidator(_time_zone)]
    # A list: strict pydantic refuses TOML's array for a tuple.
    dates: list[date]
    through: date  # the last day the dates are complete for
    checked: date  # when they were last compared with `page`
    page: Text


class EventsConfig(BaseModel):
    """What `events.toml` holds, and all it may hold."""

    model_config = STRICT

    fed_rate_decision: KindSchedule
    ecb_rate_decision: KindSchedule
    us_cpi: KindSchedule
    us_jobs: KindSchedule

    def by_kind(self) -> dict[EventKind, KindSchedule]:
        return {kind: getattr(self, kind) for kind in EVENT_KINDS}


class EventsConfigError(ConfigFileError):
    what = "events list"


def load_events_config(path: Path) -> EventsConfig:
    """
    Read and check `path`. Raises `EventsConfigError` naming every problem: a
    missing or unreadable file, invalid TOML, a missing or unknown key or kind,
    a value of the wrong type, an unknown time zone, a date listed twice or one
    after its kind's `through`.

    """
    raw = read_toml(path, EVENTS_FILE, EventsConfigError)
    parsed: EventsConfig | None = None
    problems: list[str] = []
    try:
        parsed = EventsConfig.model_validate(raw)
    except ValidationError as error:
        problems = [value_problem(e) for e in error.errors()]
    problems.extend(_date_problems(raw))
    if problems or parsed is None:
        raise EventsConfigError(path, problems)
    return parsed


def _date_problems(raw: Mapping[str, Any]) -> list[str]:
    """
    A problem for each date listed twice or after its kind's `through`, on the
    raw TOML, so it's reported alongside the per-value problems.

    """
    problems: list[str] = []
    for kind in EVENT_KINDS:
        table: object = raw.get(kind)
        if not isinstance(table, dict):
            continue
        schedule = cast(dict[str, object], table)
        entries = schedule.get("dates")
        if not isinstance(entries, list):
            continue
        through = schedule.get("through")
        seen: set[date] = set()
        for index, entry in enumerate(cast(list[object], entries)):
            # A datetime is a date too; pydantic reports that one.
            if type(entry) is not date:
                continue
            key = f"{kind}.dates.{index} = {entry.isoformat()}"
            if entry in seen:
                problems.append(f"{key}: listed twice")
            seen.add(entry)
            if type(through) is date and entry > through:
                problems.append(f"{key}: after through ({through.isoformat()})")
    return problems
