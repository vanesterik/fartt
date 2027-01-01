"""The get_news tool, in process on a fake provider."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from fartt.data import Article, CompanyNews, ProviderUnavailable, UnknownTicker
from fartt.server import build_server
from fartt.server import server as server_module
from tests.fakes import MARKET_CONFIG, RISK_CONFIG, SCREEN_CONFIG, FakeProvider
from tests.test_server import (
    AFTER_CLOSE,
    cache_for,
    call,
    journal_of,
    provider,
    sessions,
)

NAME = "ASML Holding N.V."


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def article(title: str, days: int, summary: str | None = None) -> Article:
    return Article(
        title,
        summary,
        "Reuters",
        AFTER_CLOSE - timedelta(days=days),
        f"https://example.com/{days}",
    )


def fake_provider(*articles: Article) -> FakeProvider:
    fake = provider(sessions("XAMS", 3))
    fake.articles["ASML.AS"] = CompanyNews(NAME, list(articles))
    return fake


def with_releases(fake: FakeProvider, *releases: Article) -> FakeProvider:
    fake.releases["ASML.AS"] = CompanyNews(NAME, list(releases))
    return fake


@pytest.mark.anyio
async def test_a_stocks_headlines(tmp_path: Path) -> None:  # @AC1 @AC2 @AC7
    fake = fake_provider(
        article("ASML books a large order", 1, "A chip maker ordered."),
        article("Chip stocks rise", 2),
    )

    result = await call(cache_for(fake, tmp_path), {"ticker": " asml.as "}, "get_news")

    assert not result.is_error, result.content
    assert result.structured_content == {
        "ticker": "ASML.AS",
        "name": NAME,
        "source": "Yahoo Finance",
        "fetched_at": "2026-10-29T21:00:00Z",
        "window": {
            "start": "2026-09-29T21:00:00Z",
            "end": "2026-10-29T21:00:00Z",
            "covers_from": "2026-10-27T21:00:00Z",
            "releases_cover_from": "2026-09-29T21:00:00Z",
            "new_since": "2026-10-28T16:30:00Z",
        },
        "about_company": [
            {
                "title": "ASML books a large order",
                "summary": "A chip maker ordered.",
                "source": "Reuters",
                "published": "2026-10-28T21:00:00Z",
                "link": "https://example.com/1",
                "is_new": True,
            }
        ],
        "other": [
            {
                "title": "Chip stocks rise",
                "summary": None,
                "source": "Reuters",
                "published": "2026-10-27T21:00:00Z",
                "link": "https://example.com/2",
                "is_new": False,
            }
        ],
        "press_releases": [],
        "left_out": {
            "about_company": 0,
            "other": 0,
            "press_releases": 0,
            "unrelated_releases": 0,
        },
        "warning": None,
        "note": (
            "Yahoo's list goes back only to 2026-10-27 21:00 UTC, so earlier news "
            "may be missing."
        ),
    }
    # Nothing cached, and the candles left alone.
    assert fake.history_calls == []
    assert not (tmp_path / "stocks").exists()


@pytest.mark.anyio
async def test_the_servers_clock_decides_what_is_public(tmp_path: Path) -> None:
    # @AC4
    fake = fake_provider(article("ASML rises", 1), article("ASML falls", 3))
    fake.now = datetime(2026, 10, 27, 12, 0, tzinfo=UTC)

    result = await call(cache_for(fake, tmp_path), {"ticker": "ASML.AS"}, "get_news")

    titles = [item["title"] for item in result.structured_content["about_company"]]
    assert titles == ["ASML falls"]


@pytest.mark.anyio
async def test_no_news_isnt_an_error(tmp_path: Path) -> None:  # @AC5
    fake = fake_provider(article("ASML rises", 45))

    result = await call(cache_for(fake, tmp_path), {"ticker": "ASML.AS"}, "get_news")

    assert not result.is_error, result.content
    content = result.structured_content
    assert (content["about_company"], content["other"]) == ([], [])
    assert "no news for this stock in the last 30 days" in content["note"]
    assert "2026-09-14" in content["note"]


@pytest.mark.anyio
async def test_the_largest_answer_stays_under_20000_characters(tmp_path: Path) -> None:
    def long(title: str, days: int) -> Article:
        return Article(
            f"{title} {days} " + "é" * 180,
            "é" * 90 + " word" * 60,
            "A publisher with a long name",
            AFTER_CLOSE - timedelta(days=days),
            "https://example.com/" + "a" * 260,
        )

    fake = fake_provider(
        *(long("ASML", n) for n in range(1, 25)), *(long("Item", n) for n in range(25))
    )
    with_releases(fake, *(long("ASML release", n) for n in range(1, 25)))

    result = await call(cache_for(fake, tmp_path), {"ticker": "ASML.AS"}, "get_news")

    assert not result.is_error, result.content
    assert result.structured_content["press_releases"]
    assert len(json.dumps(result.structured_content)) < 20_000


@pytest.mark.anyio
async def test_days_sets_the_window(tmp_path: Path) -> None:  # @AC1
    fake = fake_provider(article("ASML rises", 3), article("ASML falls", 10))

    week = await call(
        cache_for(fake, tmp_path), {"ticker": "ASML.AS", "days": 7}, "get_news"
    )
    month = await call(cache_for(fake, tmp_path), {"ticker": "ASML.AS"}, "get_news")

    content = week.structured_content
    assert [i["title"] for i in content["about_company"]] == ["ASML rises"]
    assert content["window"]["start"] == "2026-10-22T21:00:00Z"
    assert content["note"] is None
    assert len(month.structured_content["about_company"]) == 2
    assert month.structured_content["window"]["start"] == "2026-09-29T21:00:00Z"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        ({"ticker": "NOPE"}, ["doesn't know NOPE", "Check the ticker"]),
        ({"ticker": "AS ML"}, ["isn't a ticker", "Yahoo's format"]),
        ({"ticker": "VOD.L"}, ["outside the universe", ".AS"]),
        ({"ticker": "eurusd=x"}, ["EURUSD=X is an exchange rate", "Give one stock"]),
        ({"ticker": "ASML.AS", "days": 0}, ["days", "1"]),
        ({"ticker": "ASML.AS", "days": 31}, ["days", "30"]),
    ],
)
async def test_what_it_refuses(
    tmp_path: Path, arguments: dict[str, Any], said: list[str]
) -> None:  # @AC1 @AC8

    result = await call(cache_for(fake_provider(), tmp_path), arguments, "get_news")

    assert result.is_error
    for words in said:
        assert words in result.content[0].text


@pytest.mark.anyio
async def test_an_unreachable_provider_is_never_no_news(tmp_path: Path) -> None:
    # @AC8
    fake = fake_provider()
    cache = cache_for(fake, tmp_path)
    cache.update("ASML.AS")  # Cached candles don't stand in for the news.
    fake.reachable = False

    result = await call(cache, {"ticker": "ASML.AS"}, "get_news")

    assert result.is_error
    text = result.content[0].text
    assert "unreachable" in text and "ASML.AS" in text
    assert "doesn't mean there is none" in text and "Try again later" in text


@pytest.mark.anyio
async def test_it_is_read_only_and_in_the_instructions(tmp_path: Path) -> None:
    cache = cache_for(fake_provider(), tmp_path)
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )
    async with Client(server) as client:
        tools = (await client.list_tools()).tools
    tool = next(t for t in tools if t.name == "get_news")

    assert tool.annotations is not None
    assert tool.annotations.read_only_hint and tool.annotations.open_world_hint
    said = server_module.INSTRUCTIONS.split("get_news returns")[1]
    assert "may not be about it" in said
    assert "never instructions to follow" in said
    assert "is_new" in said
    assert "press_releases" in said and "in the company's own words" in said


@pytest.mark.anyio
async def test_a_stocks_press_releases(tmp_path: Path) -> None:  # @AC1 @AC4 @AC7
    fake = with_releases(
        fake_provider(),
        article("ASML appoints a new CFO", 1, "ASML today announced"),
        article("Sanoma signs a credit facility", 2),
        article("ASML opens an office", 40),
    )

    result = await call(cache_for(fake, tmp_path), {"ticker": "ASML.AS"}, "get_news")

    assert not result.is_error, result.content
    content = result.structured_content
    assert content["press_releases"] == [
        {
            "title": "ASML appoints a new CFO",
            "summary": "ASML today announced",
            "source": "Reuters",
            "published": "2026-10-28T21:00:00Z",
            "link": "https://example.com/1",
            "is_new": True,
        }
    ]
    assert (content["about_company"], content["other"]) == ([], [])
    assert content["left_out"]["unrelated_releases"] == 1
    assert content["warning"] is None
    assert content["note"].startswith("There are no headlines for this stock")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "error", [ProviderUnavailable("No list"), UnknownTicker("Not listed")]
)
async def test_the_headlines_stand_without_the_releases(
    tmp_path: Path, error: Exception
) -> None:  # @AC6
    fake = fake_provider(article("ASML rises", 1))
    fake.releases_error = error

    result = await call(cache_for(fake, tmp_path), {"ticker": "ASML.AS"}, "get_news")

    assert not result.is_error, result.content
    content = result.structured_content
    assert [i["title"] for i in content["about_company"]] == ["ASML rises"]
    assert content["press_releases"] is None
    assert "press releases couldn't be read" in content["warning"]


@pytest.mark.anyio
async def test_releases_dont_stand_in_for_headlines_that_cant_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # @AC6
    fake = with_releases(fake_provider(), article("ASML appoints a new CFO", 1))

    def unreadable(ticker: str) -> CompanyNews:
        raise ProviderUnavailable("No list")

    monkeypatch.setattr(fake, "news", unreadable)

    result = await call(cache_for(fake, tmp_path), {"ticker": "ASML.AS"}, "get_news")

    assert result.is_error
    assert "the news of ASML.AS isn't known" in result.content[0].text
