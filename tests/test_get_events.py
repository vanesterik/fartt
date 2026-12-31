"""The get_events tool, in process on a fake provider."""

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from fartt.data import CompanyEvents
from fartt.server import build_server
from fartt.server import server as server_module
from tests.fakes import MARKET_CONFIG, RISK_CONFIG, SCREEN_CONFIG, FakeProvider
from tests.test_server import cache_for, call, journal_of, provider, sessions

ASML_EVENTS = CompanyEvents(
    is_fund=False,
    next_earnings=date(2026, 11, 20),
    earnings_estimated=True,
    last_earnings=date(2026, 10, 14),
    ex_dividend=date(2026, 8, 3),
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def fake_provider() -> FakeProvider:
    fake = provider(sessions("XAMS", 3))
    fake.events["ASML.AS"] = ASML_EVENTS
    return fake


@pytest.mark.anyio
async def test_a_stocks_events_over_the_default_horizon(tmp_path: Path) -> None:
    # @AC1 @AC2 @AC3
    fake = fake_provider()

    result = await call(
        cache_for(fake, tmp_path), {"ticker": " asml.as "}, "get_events"
    )

    assert not result.is_error, result.content
    assert result.structured_content == {
        "ticker": "ASML.AS",
        "exchange": "XAMS",
        "window": {"first": "2026-10-29", "last": "2026-11-26", "sessions": 20},
        "earnings": {"date": "2026-11-20", "estimated": True, "sessions_until": 16},
        "dividend": {
            "next_ex_date": None,
            "sessions_until": None,
            "last_ex_date": "2026-08-03",
        },
        "warning": (
            "Earnings fall inside the horizon: 2026-11-20, 16 sessions after the "
            "newest closed session. They can gap the price through a stop. The "
            "date is an estimate and can move."
        ),
        "note": "No ex-dividend date ahead is announced.",
    }
    # Nothing cached, and the candles left alone.
    assert fake.history_calls == []
    assert not (tmp_path / "stocks").exists()


@pytest.mark.anyio
async def test_the_horizon_moves_the_limit(tmp_path: Path) -> None:  # @AC2
    cache = cache_for(fake_provider(), tmp_path)

    result = await call(cache, {"ticker": "ASML.AS", "horizon": 5}, "get_events")

    assert result.structured_content["window"]["last"] == "2026-11-05"
    assert result.structured_content["warning"] is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        ({"ticker": "NOPE"}, ["doesn't know NOPE", "Check the ticker"]),
        ({"ticker": "AS ML"}, ["isn't a ticker", "Yahoo's format"]),
        ({"ticker": "VOD.L"}, ["outside the universe", ".AS"]),
        ({"ticker": "eurusd=x"}, ["EURUSD=X is an exchange rate", "Give one stock"]),
        ({"ticker": "ASML.AS", "horizon": 4}, ["horizon", "5"]),
        ({"ticker": "ASML.AS", "horizon": 61}, ["horizon", "60"]),
    ],
)
async def test_what_it_refuses(
    tmp_path: Path, arguments: dict[str, Any], said: list[str]
) -> None:  # @AC7
    result = await call(cache_for(fake_provider(), tmp_path), arguments, "get_events")

    assert result.is_error
    for words in said:
        assert words in result.content[0].text


@pytest.mark.anyio
async def test_an_unreachable_provider_is_an_error(tmp_path: Path) -> None:  # @AC7
    fake = fake_provider()
    cache = cache_for(fake, tmp_path)
    cache.update("ASML.AS")  # Cached candles don't stand in for the dates.
    fake.reachable = False

    result = await call(cache, {"ticker": "ASML.AS"}, "get_events")

    assert result.is_error
    text = result.content[0].text
    assert "unreachable" in text and "ASML.AS" in text
    assert "Try again later" in text


@pytest.mark.anyio
async def test_it_is_read_only_and_in_the_instructions(tmp_path: Path) -> None:
    cache = cache_for(fake_provider(), tmp_path)
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )
    async with Client(server) as client:
        tools = (await client.list_tools()).tools
    tool = next(t for t in tools if t.name == "get_events")

    assert tool.annotations is not None
    assert tool.annotations.read_only_hint and tool.annotations.open_world_hint
    sentence = server_module.INSTRUCTIONS.split("get_events returns")[1].split(". ")[0]
    assert "earnings" in sentence and "ex-dividend" in sentence
