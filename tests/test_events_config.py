import subprocess
from datetime import date, time
from pathlib import Path

import pytest

from fartt.events_config import (
    EVENT_KINDS,
    EVENTS_FILE,
    EventsConfigError,
    load_events_config,
)

ROOT = Path(__file__).resolve().parents[1]
CHECKED_IN = ROOT / "assets" / EVENTS_FILE

DATES = {
    "fed_rate_decision": [
        (1, 27),
        (3, 17),
        (4, 28),
        (6, 9),
        (7, 28),
        (9, 15),
        (11, 17),
    ],
    "ecb_rate_decision": [
        (2, 4),
        (3, 18),
        (4, 29),
        (6, 10),
        (7, 22),
        (9, 9),
        (10, 28),
        (12, 16),
    ],
    "us_cpi": [
        (1, 13),
        (2, 11),
        (3, 10),
        (4, 13),
        (5, 12),
        (6, 10),
        (7, 14),
        (8, 11),
        (9, 14),
        (10, 14),
        (11, 10),
        (12, 10),
    ],
    "us_jobs": [
        (1, 8),
        (2, 5),
        (3, 5),
        (4, 2),
        (5, 7),
        (6, 4),
        (7, 2),
        (8, 6),
        (9, 3),
        (10, 8),
        (11, 5),
        (12, 3),
    ],
}


def changed(tmp_path: Path, *changes: tuple[str, str]) -> Path:
    """A copy of the checked-in list with each `(old, new)` replaced once."""
    text = CHECKED_IN.read_text()
    for old, new in changes:
        assert old in text
        text = text.replace(old, new, 1)
    path = tmp_path / EVENTS_FILE
    path.write_text(text)
    return path


def problems(path: Path) -> str:
    with pytest.raises(EventsConfigError) as raised:
        load_events_config(path)
    return str(raised.value)


@pytest.mark.parametrize(
    ("kind", "name", "market", "at", "time_zone"),
    [
        (
            "fed_rate_decision",
            "Fed rate decision",
            "us",
            time(14, 0),
            "America/New_York",
        ),
        (
            "ecb_rate_decision",
            "ECB rate decision",
            "europe",
            time(14, 15),
            "Europe/Berlin",
        ),
        ("us_cpi", "US inflation (CPI)", "us", time(8, 30), "America/New_York"),
        ("us_jobs", "US jobs report", "us", time(8, 30), "America/New_York"),
    ],
)
def test_the_checked_in_file_holds_the_specs_dates(
    kind: str, name: str, market: str, at: time, time_zone: str
) -> None:
    # @AC6
    config = load_events_config(CHECKED_IN)
    schedules = config.by_kind()
    assert list(schedules) == list(EVENT_KINDS)
    schedule = schedules[kind]

    assert (schedule.name, schedule.market) == (name, market)
    assert (schedule.time, schedule.time_zone) == (at, time_zone)
    assert schedule.dates == [date(2027, month, day) for month, day in DATES[kind]]
    assert schedule.through == date(2027, 12, 31)
    assert schedule.checked == date(2026, 12, 29)


def test_the_checked_in_file_is_tracked() -> None:
    # @AC6
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "assets/events.toml"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )

    assert tracked.returncode == 0, tracked.stderr


def test_a_missing_file_says_to_copy_the_repositorys(tmp_path: Path) -> None:
    # @AC4
    path = tmp_path / EVENTS_FILE

    message = problems(path)

    assert str(path) in message
    assert "doesn't exist" in message
    assert "copy the repository's assets/events.toml" in message


def test_an_unreadable_file(tmp_path: Path) -> None:
    # @AC4
    path = tmp_path / EVENTS_FILE
    path.mkdir()

    assert "can't be read" in problems(path)


def test_invalid_toml(tmp_path: Path) -> None:
    # @AC4
    path = changed(tmp_path, ("time = 14:00:00", "time = 14:00"))

    assert "isn't valid TOML" in problems(path)


def test_no_dates_left_is_a_valid_list(tmp_path: Path) -> None:
    text = CHECKED_IN.read_text()
    start = text.index("dates = [", text.index("[us_cpi]"))
    end = text.index("]\n", start) + 1
    path = tmp_path / EVENTS_FILE
    path.write_text(text[:start] + "dates = []" + text[end:])

    assert load_events_config(path).us_cpi.dates == []


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ('name = "Fed rate decision"\n', "", "fed_rate_decision.name: missing"),
        ('name = "Fed rate decision"', 'name = ""', "fed_rate_decision.name = '':"),
        ('market = "us"', 'market = "asia"', "fed_rate_decision.market = 'asia':"),
        ("time = 14:00:00", 'time = "14:00"', "fed_rate_decision.time = '14:00':"),
        (
            "America/New_York",
            "America/Newyork",
            "fed_rate_decision.time_zone = 'America/Newyork': not a known time zone",
        ),
        ("America/New_York", "", "fed_rate_decision.time_zone = '': not a known"),
        ("2027-01-27", '"2027-01-27"', "fed_rate_decision.dates.0 = '2027-01-27':"),
        ("2027-01-27", "2027-01-27T14:00:00", "fed_rate_decision.dates.0 ="),
        (
            "2027-03-17",
            "2027-01-27",
            "fed_rate_decision.dates.1 = 2027-01-27: listed twice",
        ),
        (
            "2027-11-17",
            "2028-01-26",
            "fed_rate_decision.dates.6 = 2028-01-26: after through (2027-12-31)",
        ),
        (
            "[fed_rate_decision]",
            "[fed_rate_decision]\nnote = 1",
            "fed_rate_decision.note = 1: not a known key",
        ),
        ("[us_cpi]", "[uk_cpi]", "us_cpi: missing"),
        ("[us_cpi]", "[uk_cpi]", "not a known key"),
    ],
)
def test_a_value_it_cant_accept_names_key_value_and_problem(
    tmp_path: Path, old: str, new: str, expected: str
) -> None:
    # @AC4
    assert expected in problems(changed(tmp_path, (old, new)))


def test_every_problem_is_listed(tmp_path: Path) -> None:
    # @AC4
    path = changed(
        tmp_path,
        ("time = 14:00:00", 'time = "14:00"'),
        ("2027-03-17", "2027-01-27"),
        ("2027-12-16", "2028-02-03"),
    )

    lines = problems(path).splitlines()

    assert len(lines) == 4
    assert str(path) in lines[0]
    assert "fed_rate_decision.time" in lines[1]
    assert "fed_rate_decision.dates.1 = 2027-01-27: listed twice" in lines[2]
    assert "ecb_rate_decision.dates.7 = 2028-02-03: after through" in lines[3]
