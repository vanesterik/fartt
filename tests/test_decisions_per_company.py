"""get_decisions finds the calls on every listing of a company (#248)."""

from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from fartt.data import Listing
from fartt.journal import DecisionDraft
from fartt.server import build_server
from fartt.server import server as server_module
from fartt.stock_cache import StockCache
from tests.fakes import (
    MARKET_CONFIG,
    RISK_CONFIG,
    SCREEN_CONFIG,
    FakeProvider,
    decision_draft,
    decision_score,
    screened_stock,
)
from tests.test_one_plan_per_company import with_new_york
from tests.test_screen_tool import provider as screening
from tests.test_screen_tool import screen
from tests.test_server import (
    cache_for,
    get_decisions,
    journal_of,
    provider,
    seed,
    sessions,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def listed_twice(name: str = "ASML Holding N.V.") -> FakeProvider:
    """ASML.AS and AAPL, and ASML in New York, called `name`."""
    return with_new_york(provider(sessions("XAMS", 3)), name)


def on(ticker: str) -> DecisionDraft:
    """A call on a US ticker."""
    return decision_draft(ticker=ticker, currency="USD", exchange="XNYS")


async def read(cache: StockCache, **arguments: Any) -> Any:
    result = await get_decisions(cache, **arguments)
    assert not result.is_error, result.content
    return result.structured_content


def found(content: Any) -> list[tuple[int, str]]:
    return [(entry["id"], entry["ticker"]) for entry in content["decisions"]]


def files(folder: Path) -> dict[str, bytes | None]:
    """Every file under `folder` with its content, and every folder."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        if path.is_file()
        else None
        for path in folder.rglob("*")
    }


@pytest.mark.anyio
@pytest.mark.parametrize("cached", [(), ("ASML.AS",), ("ASML.AS", "ASML")])
async def test_an_open_call_on_another_listing_is_found(
    tmp_path: Path, cached: tuple[str, ...]
) -> None:
    # @AC1
    cache = cache_for(listed_twice(), tmp_path)
    for ticker in cached:
        cache.update(ticker)
    seed(cache, decision_draft())

    content = await read(cache, ticker=" asml ")

    assert found(content) == [(1, "ASML.AS")]
    assert content["decisions"][0]["status"] == "open"
    assert content["note"] is None


@pytest.mark.anyio
async def test_status_limit_and_total_count_every_listing(tmp_path: Path) -> None:
    # @AC2
    cache = cache_for(listed_twice(), tmp_path)
    seed(cache, decision_draft(), on("ASML"), on("AAPL"), decision_draft())
    journal_of(cache).append_score(decision_score(2))

    every = await read(cache, ticker="ASML")
    still_open = await read(cache, ticker="ASML", status="open")
    scored = await read(cache, ticker="ASML.AS", status="scored")
    newest = await read(cache, ticker="ASML", limit=1)

    assert found(every) == [(4, "ASML.AS"), (2, "ASML"), (1, "ASML.AS")]
    assert every["total"] == 3
    assert (found(still_open), still_open["total"]) == (
        [(4, "ASML.AS"), (1, "ASML.AS")],
        2,
    )
    assert (found(scored), scored["total"]) == ([(2, "ASML")], 1)
    assert (found(newest), newest["total"]) == ([(4, "ASML.AS")], 3)
    assert "newest 1 of 3" in newest["note"]


@pytest.mark.anyio
async def test_a_company_with_another_name_is_left_out(tmp_path: Path) -> None:
    # @AC3
    cache = cache_for(listed_twice(name="Another N.V."), tmp_path)
    seed(cache, decision_draft(), on("AAPL"))

    content = await read(cache, ticker="ASML")

    assert (found(content), content["total"]) == ([], 0)
    assert content["note"] == "No calls match ticker=ASML."


@pytest.mark.anyio
async def test_yahoo_isnt_asked_without_a_ticker(tmp_path: Path) -> None:
    # @AC3
    fake = listed_twice()
    cache = cache_for(fake, tmp_path)
    seed(cache, decision_draft(), on("ASML"))

    content = await read(cache)

    assert found(content) == [(2, "ASML"), (1, "ASML.AS")]
    assert fake.listing_calls == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("arguments", "asked"),
    [
        ({"ticker": "ASML.AS"}, []),  # No calls on other tickers
        ({"ticker": "ASML", "status": "scored"}, []),  # None that could match
        ({"ticker": "ASML"}, ["ASML", "ASML.AS"]),
    ],
)
async def test_yahoo_is_asked_only_when_the_answer_can_depend_on_it(
    tmp_path: Path, arguments: dict[str, str], asked: list[str]
) -> None:
    fake = listed_twice()
    cache = cache_for(fake, tmp_path)
    seed(cache, decision_draft(), decision_draft())

    await read(cache, **arguments)

    assert fake.listing_calls == asked


@pytest.mark.anyio
async def test_cached_names_arent_asked_again(tmp_path: Path) -> None:
    fake = listed_twice()
    cache = cache_for(fake, tmp_path)
    for ticker in ("ASML", "ASML.AS"):
        cache.update(ticker)
    seed(cache, decision_draft())
    fake.listing_calls.clear()

    assert found(await read(cache, ticker="ASML")) == [(1, "ASML.AS")]
    assert fake.listing_calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("why", ["unreachable", "unknown"])
@pytest.mark.parametrize("missing", ["ASML", "ASML.AS"])
async def test_a_name_that_cant_be_had_is_noted(
    tmp_path: Path, why: str, missing: str
) -> None:
    # @AC4: the ticker asked for, or one in the journal.
    fake = listed_twice()
    if why == "unreachable":
        fake.unreachable = {missing}
    else:
        del fake.listings[missing]
    cache = cache_for(fake, tmp_path)
    seed(cache, decision_draft(), on("ASML"))

    content = await read(cache, ticker="ASML")

    assert (found(content), content["total"]) == ([(2, "ASML")], 1)
    assert content["note"] == (
        f"Couldn't check which company {missing} belongs to: no name is cached and "
        "Yahoo gave none. Calls on another listing of the company could be missing."
    )


@pytest.mark.anyio
async def test_an_unchecked_ticker_is_noted_beside_an_empty_list(
    tmp_path: Path,
) -> None:
    # @AC4: on an exchange outside the universe no name can be had either.
    cache = cache_for(listed_twice(), tmp_path)
    seed(cache, decision_draft())

    content = await read(cache, ticker="SAP.DE")

    assert found(content) == []
    assert content["note"].startswith(
        "No calls match ticker=SAP.DE. Couldn't check which company SAP.DE belongs to"
    )


@pytest.mark.anyio
async def test_the_note_names_at_most_max_unchecked_tickers(tmp_path: Path) -> None:
    cache = cache_for(listed_twice(), tmp_path)
    limit = server_module.MAX_UNCHECKED
    seed(cache, *(on(f"X{number:03}") for number in range(limit + 2)))

    note = (await read(cache, ticker="ASML"))["note"]

    assert f"X{limit - 1:03} and 2 more belongs to" in note
    assert f"X{limit:03}" not in note
    assert len(note) < 1000


@pytest.mark.anyio
async def test_a_damaged_cached_listing_is_asked_from_yahoo(tmp_path: Path) -> None:
    cache = cache_for(listed_twice(), tmp_path)
    cache.update("ASML.AS")
    (cache.directory("ASML.AS") / "listing.json").write_text("not json")
    seed(cache, decision_draft())

    assert found(await read(cache, ticker="ASML")) == [(1, "ASML.AS")]


@pytest.mark.anyio
async def test_reading_writes_nothing(tmp_path: Path) -> None:
    # @AC5: AAPL is cached, the other two names are asked from Yahoo.
    fake = listed_twice()
    cache = cache_for(fake, tmp_path)
    cache.update("AAPL")
    seed(cache, decision_draft(), on("AAPL"))
    fake.listing_calls.clear()
    before = files(tmp_path)

    await read(cache, ticker="ASML")

    assert fake.listing_calls == ["ASML", "ASML.AS"]
    assert files(tmp_path) == before


@pytest.mark.anyio
async def test_the_call_the_screen_marks_is_found(tmp_path: Path) -> None:
    # @AC7
    fake = screening()
    name = "Okeanis Eco Tankers Corp."
    fake.screens = {
        "us": [screened_stock("ECO", name=name, average_volume_3m=9_000_000.0)],
        "europe": [screened_stock("OET.OL", name=name)],
    }
    fake.listings["ECO"] = Listing("ECO", name, "USD", "XNYS")
    fake.listings["OET.OL"] = Listing("OET.OL", name, "NOK", "XOSL")
    cache = cache_for(fake, tmp_path)
    seed(cache, decision_draft(ticker="OET.OL", currency="NOK", exchange="XOSL"))

    (stock,) = (await screen(cache))["markets"]["us"]["stocks"]
    assert (stock["ticker"], stock["other_listings"], stock["open_call"]) == (
        "ECO",
        ["OET.OL"],
        1,
    )

    assert found(await read(cache, ticker=stock["ticker"])) == [(1, "OET.OL")]


@pytest.mark.anyio
async def test_the_tool_is_read_only_and_open_world(tmp_path: Path) -> None:
    # @AC5
    cache = cache_for(listed_twice(), tmp_path)
    server = build_server(
        cache, journal_of(cache), RISK_CONFIG, MARKET_CONFIG, SCREEN_CONFIG
    )
    async with Client(server) as client:
        tools = (await client.list_tools()).tools

    tool = next(tool for tool in tools if tool.name == "get_decisions")
    assert tool.annotations.read_only_hint and tool.annotations.open_world_hint
