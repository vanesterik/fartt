from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from fartt.events_config import EVENT_KINDS, EVENTS_FILE
from fartt.journal import Journal
from fartt.server import build_server
from fartt.server import server as server_module
from fartt.stock_cache import StockCache
from tests.fakes import MARKET_CONFIG, RISK_CONFIG, SCREEN_CONFIG, FakeProvider

ROOT = Path(__file__).resolve().parents[1]
CHECKED_IN = ROOT / "assets" / EVENTS_FILE
CPI_AFTER_JANUARY = (
    "2027-02-11, 2027-03-10, 2027-04-13, 2027-05-12, 2027-06-10,\n"
    "    2027-07-14, 2027-08-11, 2027-09-14, 2027-10-14, 2027-11-10, 2027-12-10,\n"
    "]\nthrough = 2027-12-31"
)
FED_CHECKED = """through = 2027-12-31
checked = 2026-12-29
page = "https://www.federalreserve.gov"""
PAGES = [
    "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    "https://www.ecb.europa.eu/press/calendars/mgcgc/html/index.en.html",
    "https://www.bls.gov/schedule/news_release/cpi.htm",
    "https://www.bls.gov/schedule/news_release/empsit.htm",
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def at(day: str, clock: str = "21:00") -> datetime:
    return datetime.fromisoformat(f"{day}T{clock}:00+00:00")


def cache_for(fake: FakeProvider, assets_dir: Path) -> StockCache:
    return StockCache(fake, assets_dir, clock=lambda: fake.now)


def journal_of(cache: StockCache) -> Journal:
    return Journal(cache.directory("AAPL").parents[1] / "journal")


async def events(
    tmp_path: Path,
    now: datetime,
    ticker: str | None = "ASML.AS",
    file: Path = CHECKED_IN,
) -> Any:
    """What `get_macro_events` returns at `now`, for a provider that never answers."""
    fake = FakeProvider({}, {}, now)
    fake.reachable = False
    cache = cache_for(fake, tmp_path)
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG, file
    )
    arguments = {} if ticker is None else {"ticker": ticker}
    async with Client(server) as client:
        result = await client.call_tool("get_macro_events", arguments)
    assert not result.is_error, result.content
    return result.structured_content


def changed(tmp_path: Path, *changes: tuple[str, str]) -> Path:
    """A copy of the checked-in list with each `(old, new)` replaced once."""
    text = CHECKED_IN.read_text()
    for old, new in changes:
        assert old in text
        text = text.replace(old, new, 1)
    path = tmp_path / EVENTS_FILE
    path.write_text(text)
    return path


def cpi_through(tmp_path: Path, through: str) -> Path:
    """The list with only CPI's January date, complete up to `through`."""
    return changed(tmp_path, (CPI_AFTER_JANUARY, f"]\nthrough = {through}"))


def fed_checked(tmp_path: Path, checked: str) -> Path:
    return changed(tmp_path, (FED_CHECKED, FED_CHECKED.replace("2026-12-29", checked)))


def listed(content: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(e["kind"], e["date"], e["time"]) for e in content["events"]]


@pytest.mark.parametrize(
    ("now", "ticker", "window", "expected"),
    [
        # A US and a European event, for both stocks, in their own time
        (
            at("2027-02-03"),
            "ASML.AS",
            ("2027-02-04", "2027-02-10"),
            [
                ("ecb_rate_decision", "2027-02-04", "14:15"),
                ("us_jobs", "2027-02-05", "14:30"),
            ],
        ),
        (
            at("2027-02-03", "22:00"),
            "AAPL",
            ("2027-02-04", "2027-02-10"),
            [
                ("ecb_rate_decision", "2027-02-04", "08:15"),
                ("us_jobs", "2027-02-05", "08:30"),
            ],
        ),
        # Before the open, today is the first session
        (
            at("2027-02-04", "07:59"),
            "ASML.AS",
            ("2027-02-04", "2027-02-10"),
            [
                ("ecb_rate_decision", "2027-02-04", "14:15"),
                ("us_jobs", "2027-02-05", "14:30"),
            ],
        ),
        # While open, tomorrow is. The minute itself still counts, a minute
        # later it's over
        (
            at("2027-02-04", "13:15"),
            "ASML.AS",
            ("2027-02-05", "2027-02-11"),
            [
                ("ecb_rate_decision", "2027-02-04", "14:15"),
                ("us_jobs", "2027-02-05", "14:30"),
                ("us_cpi", "2027-02-11", "14:30"),
            ],
        ),
        (
            at("2027-02-04", "13:16"),
            "ASML.AS",
            ("2027-02-05", "2027-02-11"),
            [
                ("us_jobs", "2027-02-05", "14:30"),
                ("us_cpi", "2027-02-11", "14:30"),
            ],
        ),
        # The evening of the last day, after the close
        (
            at("2027-01-20"),
            "ASML.AS",
            ("2027-01-21", "2027-01-27"),
            [("fed_rate_decision", "2027-01-27", "20:00")],
        ),
        # The US on summer time, Europe not yet
        (
            at("2027-03-15"),
            "ASML.AS",
            ("2027-03-16", "2027-03-22"),
            [
                ("fed_rate_decision", "2027-03-17", "19:00"),
                ("ecb_rate_decision", "2027-03-18", "14:15"),
            ],
        ),
        # Lisbon is an hour behind Amsterdam
        (
            at("2027-03-15"),
            "EDP.LS",
            ("2027-03-16", "2027-03-22"),
            [
                ("fed_rate_decision", "2027-03-17", "18:00"),
                ("ecb_rate_decision", "2027-03-18", "13:15"),
            ],
        ),
        # Amsterdam is closed on 26 and 29 March, so its window reaches further
        (
            at("2027-03-24"),
            "ASML.AS",
            ("2027-03-25", "2027-04-02"),
            [("us_jobs", "2027-04-02", "14:30")],
        ),
    ],
)
@pytest.mark.anyio
async def test_the_events_up_to_the_end_of_the_fifth_session(
    tmp_path: Path,
    now: datetime,
    ticker: str,
    window: tuple[str, str],
    expected: list[tuple[str, str, str]],
) -> None:
    # @AC1 @AC6 @AC8
    content = await events(tmp_path, now, ticker)

    assert content["ticker"] == ticker
    assert content["window"] == {"first": window[0], "last": window[1], "sessions": 5}
    assert listed(content) == expected
    assert (content["unknown"], content["note"]) == ([], None)


@pytest.mark.anyio
async def test_an_event_says_what_it_is_and_whose_market(tmp_path: Path) -> None:
    # @AC1
    content = await events(tmp_path, at("2027-02-03"))

    assert [(e["name"], e["market"]) for e in content["events"]] == [
        ("ECB rate decision", "europe"),
        ("US jobs report", "us"),
    ]


@pytest.mark.anyio
async def test_an_event_on_a_day_without_a_session_is_listed(tmp_path: Path) -> None:
    # @AC1
    file = changed(tmp_path, ("2027-04-02", "2027-03-26"))

    content = await events(tmp_path, at("2027-03-24"), file=file)

    assert listed(content) == [("us_jobs", "2027-03-26", "13:30")]


@pytest.mark.anyio
async def test_dates_in_any_order_come_out_earliest_first(tmp_path: Path) -> None:
    # @AC1
    file = changed(
        tmp_path,
        ("2027-01-08, 2027-02-05", "2027-02-05, 2027-01-08"),
        ("2027-02-11", "2027-02-09"),
    )

    content = await events(tmp_path, at("2027-02-03"), file=file)

    assert listed(content) == [
        ("ecb_rate_decision", "2027-02-04", "14:15"),
        ("us_jobs", "2027-02-05", "14:30"),
        ("us_cpi", "2027-02-09", "14:30"),
    ]


@pytest.mark.anyio
async def test_nothing_scheduled_is_an_empty_list(tmp_path: Path) -> None:
    # @AC2
    content = await events(tmp_path, at("2026-12-29"))

    assert content["events"] == []
    assert content["unknown"] == []
    assert content["window"] == {
        "first": "2026-12-30",
        "last": "2027-01-06",
        "sessions": 5,
    }
    assert "2027-01-06" in content["note"]
    assert "is scheduled" in content["note"]
    assert content["warning"] is None


@pytest.mark.anyio
async def test_a_kind_is_unknown_when_its_dates_end_too_early(tmp_path: Path) -> None:
    # @AC3
    file = cpi_through(tmp_path, "2027-02-09")

    content = await events(tmp_path, at("2027-02-03"), file=file)

    assert [kind["kind"] for kind in content["unknown"]] == ["us_cpi"]
    reason = content["unknown"][0]["reason"]
    assert "2027-02-09" in reason
    assert "2027-02-10" in reason
    assert [e["kind"] for e in content["events"]] == ["ecb_rate_decision", "us_jobs"]
    assert content["note"] is None


@pytest.mark.anyio
async def test_a_kind_complete_to_the_last_day_is_known(tmp_path: Path) -> None:
    # @AC3
    file = cpi_through(tmp_path, "2027-02-10")

    content = await events(tmp_path, at("2027-02-03"), file=file)

    assert content["unknown"] == []


@pytest.mark.anyio
async def test_no_events_with_an_unknown_kind_is_null(tmp_path: Path) -> None:
    # @AC3
    file = cpi_through(tmp_path, "2027-01-28")

    content = await events(tmp_path, at("2027-01-28", "07:00"), file=file)

    assert content["events"] is None
    assert [kind["kind"] for kind in content["unknown"]] == ["us_cpi"]
    assert "US inflation (CPI)" in content["note"]


@pytest.mark.anyio
async def test_without_a_ticker_it_answers_for_amsterdam(tmp_path: Path) -> None:
    # @AC8
    without = await events(tmp_path, at("2027-02-03"), ticker=None)
    with_ticker = await events(tmp_path, at("2027-02-03"))

    assert without["ticker"] is None
    assert without["exchange"] == "XAMS"
    assert without["window"] == with_ticker["window"]
    assert without["events"] == with_ticker["events"]


@pytest.mark.anyio
async def test_an_overdue_check_warns_with_its_age_and_page(tmp_path: Path) -> None:
    # @AC5
    content = await events(tmp_path, at("2027-01-29", "12:00"))

    lines = content["warning"].splitlines()
    assert len(lines) == 4
    for line, page in zip(lines, PAGES, strict=True):
        assert "31 days ago" in line
        assert page in line


@pytest.mark.anyio
async def test_a_check_of_30_days_ago_doesnt_warn(tmp_path: Path) -> None:
    # @AC5
    content = await events(tmp_path, at("2027-01-28", "07:00"))

    assert content["events"] == []
    assert content["warning"] is None


@pytest.mark.anyio
async def test_an_overdue_check_warns_without_events_too(tmp_path: Path) -> None:
    # @AC5
    file = fed_checked(tmp_path, "2026-11-18")

    content = await events(tmp_path, at("2026-12-29"), file=file)

    assert content["events"] == []
    [line] = content["warning"].splitlines()
    assert "Fed rate decision" in line
    assert "41 days ago" in line
    assert PAGES[0] in line


@pytest.mark.anyio
async def test_a_check_in_the_future_warns(tmp_path: Path) -> None:
    file = fed_checked(tmp_path, "2027-12-29")

    content = await events(tmp_path, at("2026-12-29"), file=file)

    [line] = content["warning"].splitlines()
    assert "in the future" in line
    assert PAGES[0] in line


@pytest.mark.anyio
async def test_a_check_dated_tomorrow_doesnt_warn(tmp_path: Path) -> None:
    file = fed_checked(tmp_path, "2026-12-30")

    content = await events(tmp_path, at("2026-12-29"), file=file)

    assert content["warning"] is None


@pytest.mark.anyio
async def test_it_calls_no_provider_and_writes_nothing(tmp_path: Path) -> None:
    fake = FakeProvider({}, {}, at("2027-02-03"))
    cache = cache_for(fake, tmp_path)
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG, CHECKED_IN
    )

    async with Client(server) as client:
        result = await client.call_tool("get_macro_events", {"ticker": "ASML.AS"})

    assert not result.is_error
    assert fake.history_calls == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("ticker", ["EURUSD=X", "VOD.L", "GC=F", ""])
@pytest.mark.anyio
async def test_a_ticker_the_procedure_refuses_is_refused(
    tmp_path: Path, ticker: str
) -> None:
    fake = FakeProvider({}, {}, at("2027-02-03"))
    cache = cache_for(fake, tmp_path)
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG, CHECKED_IN
    )

    async with Client(server) as client:
        result = await client.call_tool("get_macro_events", {"ticker": ticker})

    assert result.is_error
    assert result.content[0].text.endswith(server_module.TICKER_FORMAT)


@pytest.mark.parametrize("state", ["missing", "unreadable", "invalid"])
@pytest.mark.anyio
async def test_an_unusable_list_still_gets_an_answer(
    tmp_path: Path, state: str
) -> None:
    # @AC4
    file = tmp_path / EVENTS_FILE
    if state == "unreadable":
        file.mkdir()
    elif state == "invalid":
        changed(
            tmp_path,
            ("time = 14:00:00", 'time = "14:00"'),
            ("2027-03-17", "2027-01-27"),
        )

    content = await events(tmp_path, at("2027-02-03"), file=file)

    assert content["events"] is None
    assert [kind["kind"] for kind in content["unknown"]] == list(EVENT_KINDS)
    assert content["window"]["last"] == "2027-02-10"
    assert content["warning"] is None
    assert str(file) in content["note"]
    if state == "invalid":
        assert "fed_rate_decision.time" in content["note"]
        assert "fed_rate_decision.dates.1" in content["note"]


@pytest.mark.anyio
async def test_an_edit_takes_effect_on_the_next_call(tmp_path: Path) -> None:
    # @AC4
    fake = FakeProvider({}, {}, at("2027-02-03"))
    cache = cache_for(fake, tmp_path)
    file = tmp_path / EVENTS_FILE
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG, file
    )
    async with Client(server) as client:
        answers = []
        for text in (None, CHECKED_IN.read_text(), "not toml"):
            if text is not None:
                file.write_text(text)
            result = await client.call_tool("get_macro_events", {})
            answers.append(result.structured_content["events"])

    assert answers[0] is None
    assert len(answers[1]) == 2
    assert answers[2] is None
