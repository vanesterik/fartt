import base64
import io
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from PIL import Image

from fartt.data import Dividend, History, Listing, exchange_calendar
from fartt.journal import Journal
from fartt.server import build_server
from fartt.server import server as server_module
from fartt.stock_cache import StockCache
from tests.fakes import (
    MARKET_CONFIG,
    RISK_CONFIG,
    SCREEN_CONFIG,
    FakeProvider,
    stock_candle,
)
from tests.test_server import oscillating, oscillating_provider, sessions

ASML = Listing("ASML.AS", "ASML Holding N.V.", "EUR", "XAMS")
EURUSD = Listing("EURUSD=X", "EUR/USD", "USD", "24/5")
AFTER_CLOSE = datetime(2026, 10, 29, 21, 0, tzinfo=UTC)
AFTER_CLOSE_27 = datetime(2026, 10, 27, 21, 0, tzinfo=UTC)
# The rising fake history never turned, so it has no zones.
NO_ZONES = (
    "No support: price never turned below the last close. "
    "No resistance: price never turned above the last close."
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def history(
    exchange: str, count: int, last: date = date(2026, 10, 29), volume: float = 1000.0
) -> History:
    """`count` sessions up to `last`, closing at 100, 101, 102, ..."""
    window = exchange_calendar(exchange).sessions_window(last.isoformat(), -count)
    days = [session.date() for session in window]
    return History(
        [stock_candle(day, 100.0 + i, volume) for i, day in enumerate(days)], [], []
    )


def provider(count: int = 300) -> FakeProvider:
    return FakeProvider(
        histories={
            "ASML.AS": history("XAMS", count),
            "EURUSD=X": history("24/5", 300, date(2026, 10, 28), volume=0.0),
        },
        listings={"ASML.AS": ASML, "EURUSD=X": EURUSD},
        now=AFTER_CLOSE,
    )


async def call(
    fake: FakeProvider,
    assets_dir: Path,
    tool: str = "render_chart",
    charts_dir: Path | None = None,
    **arguments: Any,
) -> Any:
    server = build_server(
        StockCache(fake, assets_dir, clock=lambda: fake.now),
        Journal(assets_dir / "journal"),
        RISK_CONFIG,
        MARKET_CONFIG,
        SCREEN_CONFIG,
        charts_dir=charts_dir or assets_dir / "charts",
    )
    async with Client(server) as client:
        return await client.call_tool(tool, {"ticker": "ASML.AS"} | arguments)


def answer(result: Any) -> dict[str, Any]:
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


@pytest.mark.anyio
async def test_it_returns_the_facts_and_the_saved_image(tmp_path: Path) -> None:
    # @AC1 @AC2
    result = await call(provider(), tmp_path, ticker=" asml.as ")

    facts = answer(result)
    path = tmp_path / "charts" / "ASML.AS.png"
    assert facts == {
        "ticker": "ASML.AS",
        "name": "ASML Holding N.V.",
        "currency": "EUR",
        "exchange": "XAMS",
        "path": str(path),
        "sessions": 120,
        "start": history("XAMS", 120).candles[0].date.isoformat(),
        "end": "2026-10-29",
        "close": 399.0,
        "sma_20": 389.5,
        "sma_50": 374.5,
        "sma_200": 299.5,
        "rsi": 100.0,
        "macd": {"line": 7.0, "signal": 7.0, "histogram": 0.0},
        "zones_as_of": "2026-10-29",
        "support": [],
        "resistance": [],
        "call": None,
        "is_current": True,
        "warning": None,
        "note": NO_ZONES,
    }
    assert [block.type for block in result.content] == ["text", "image"]
    assert result.structured_content is None
    image = result.content[1]
    assert image.mime_type == "image/png"
    assert base64.b64decode(image.data) == path.read_bytes()
    with Image.open(io.BytesIO(path.read_bytes())) as drawn:
        assert drawn.size == (1200, 1000)


@pytest.mark.anyio
async def test_a_second_call_replaces_the_file(tmp_path: Path) -> None:
    # @AC2
    fake = provider()
    await call(fake, tmp_path)
    path = tmp_path / "charts" / "ASML.AS.png"
    first = path.read_bytes()

    await call(fake, tmp_path, count=20)

    assert path.read_bytes() != first
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.anyio
@pytest.mark.parametrize("count", [19, 501])
async def test_a_count_out_of_range_is_refused(tmp_path: Path, count: int) -> None:
    # @AC3
    result = await call(provider(), tmp_path, count=count)

    assert result.is_error
    assert "count" in result.content[0].text
    assert not (tmp_path / "charts").exists()


@pytest.mark.anyio
async def test_a_short_history_is_drawn_with_a_note(tmp_path: Path) -> None:
    # @AC3 @AC4
    facts = answer(await call(provider(54), tmp_path))

    assert facts["sessions"] == 54
    assert facts["sma_20"] is not None
    assert facts["sma_50"] is None
    assert facts["sma_200"] is None
    assert facts["note"] == (
        "Only 54 of the 120 sessions asked for are cached. "
        "The SMA 50 isn't drawn: it needs 55 sessions, 54 are cached. "
        "The SMA 200 isn't drawn: it needs 205 sessions, 54 are cached. " + NO_ZONES
    )


@pytest.mark.anyio
@pytest.mark.parametrize("count", [1, 14, 15, 33, 34, 204, 205, 300])
async def test_the_values_equal_get_indicators(tmp_path: Path, count: int) -> None:
    # @AC4
    fake = provider(count)
    facts = answer(await call(fake, tmp_path))
    content = (await call(fake, tmp_path, "get_indicators")).structured_content

    assert facts["close"] == content["close"]
    assert facts["end"] == content["based_on"]
    for name in ("sma_20", "sma_50", "sma_200"):
        block = content[name]
        assert facts[name] == (block["value"] if block else None)
    assert facts["rsi"] == (content["rsi"]["value"] if content["rsi"] else None)
    macd = content["macd"]
    assert facts["macd"] == (
        {key: macd[key] for key in ("line", "signal", "histogram")} if macd else None
    )


@pytest.mark.anyio
async def test_the_momentum_doesnt_depend_on_the_count(tmp_path: Path) -> None:
    # @AC3
    fake = oscillating_provider()
    content = (await call(fake, tmp_path, "get_indicators")).structured_content
    for count in (20, 120, 500):
        facts = answer(await call(fake, tmp_path, count=count))
        assert facts["rsi"] == content["rsi"]["value"]
        assert facts["macd"].items() <= content["macd"].items()


@pytest.fixture
def momentum(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The RSI and MACD panels of every chart drawn."""
    given: list[list[str]] = []
    original = server_module.draw_candlestick_chart

    def spy(*arguments: Any) -> bytes:
        given.append(arguments[6])
        return original(*arguments)

    monkeypatch.setattr(server_module, "draw_candlestick_chart", spy)
    return given


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("cached", "panels", "reasons"),
    [
        (
            14,
            [],
            [
                "No RSI panel: rsi needs 15 sessions, 14 are cached.",
                "No MACD panel: macd needs 34 sessions, 14 are cached.",
            ],
        ),
        (33, ["rsi"], ["No MACD panel: macd needs 34 sessions, 33 are cached."]),
        (34, ["rsi", "macd"], []),
    ],
)
async def test_a_panel_without_enough_sessions_is_left_out(
    tmp_path: Path,
    momentum: list[list[str]],
    cached: int,
    panels: list[str],
    reasons: list[str],
) -> None:
    # @AC5
    fake = provider(cached)
    facts = answer(await call(fake, tmp_path))
    content = (await call(fake, tmp_path, "get_indicators")).structured_content

    assert momentum == [panels]
    assert (facts["rsi"] is None) == ("rsi" not in panels)
    assert (facts["macd"] is None) == ("macd" not in panels)
    assert facts["note"].count(" panel: ") == len(reasons)
    for reason in reasons:
        assert reason in facts["note"]
        assert reason.split(": ", 1)[1] in content["note"]


@pytest.mark.anyio
async def test_a_close_that_hasnt_moved_has_no_rsi_panel(
    tmp_path: Path, momentum: list[list[str]]
) -> None:
    # @AC5
    fake = provider()
    candles = fake.histories["ASML.AS"].candles
    candles[-15:] = [stock_candle(c.date, 385.0) for c in candles[-15:]]

    facts = answer(await call(fake, tmp_path))

    assert momentum == [["macd"]]
    assert facts["rsi"] is None
    assert facts["macd"] is not None
    assert (
        "No RSI panel: rsi is undefined: the close hasn't moved in 15 sessions."
    ) in facts["note"]


@pytest.mark.anyio
async def test_an_exchange_rate_has_both_panels(
    tmp_path: Path, momentum: list[list[str]]
) -> None:
    # @AC6
    facts = answer(await call(provider(), tmp_path, ticker="EURUSD=X"))

    assert momentum == [["rsi", "macd"]]
    assert facts["rsi"] is not None and facts["macd"] is not None
    assert "no volume panel" in facts["note"]


@pytest.mark.anyio
async def test_stale_data_is_drawn_and_marked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # @AC5
    titles: list[str] = []
    draw = server_module.draw_candlestick_chart

    def spy(*arguments: Any) -> bytes:
        titles.append(arguments[3])
        return draw(*arguments)

    monkeypatch.setattr(server_module, "draw_candlestick_chart", spy)
    fake = provider()
    fake.now = AFTER_CLOSE_27
    await call(fake, tmp_path)
    fake.now = AFTER_CLOSE
    fake.reachable = False

    facts = answer(await call(fake, tmp_path))
    candles = (await call(fake, tmp_path, "get_candles")).structured_content

    assert facts["is_current"] is False
    assert "2 sessions behind" in facts["warning"]
    assert facts["warning"] == candles["warning"]
    assert titles == [
        "ASML.AS - ASML Holding N.V. (EUR), 2026-10-27",
        "ASML.AS - ASML Holding N.V. (EUR), 2026-10-27 [STALE]",
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("ticker", "reachable"), [("NOSUCH", True), ("VOD.L", True), ("ASML.AS", False)]
)
async def test_it_fails_as_get_candles_does(
    tmp_path: Path, ticker: str, reachable: bool
) -> None:
    # @AC6
    fake = provider()
    fake.reachable = reachable

    chart = await call(fake, tmp_path, ticker=ticker)
    candles = await call(fake, tmp_path, "get_candles", ticker=ticker)

    assert chart.is_error and candles.is_error
    # The SDK puts the tool's name in front of its error.
    assert chart.content[0].text.replace("render_chart", "get_candles") == (
        candles.content[0].text
    )
    assert not (tmp_path / "charts").exists()


@pytest.mark.anyio
async def test_an_unwritable_charts_folder_is_named(tmp_path: Path) -> None:
    # @AC6
    blocked = tmp_path / "charts"
    blocked.write_text("")

    result = await call(provider(), tmp_path)

    assert result.is_error
    assert str(blocked) in result.content[0].text


@pytest.mark.anyio
async def test_a_failed_write_leaves_the_old_chart_and_no_half_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # @AC6
    fake = provider()
    await call(fake, tmp_path)
    path = tmp_path / "charts" / "ASML.AS.png"
    before = path.read_bytes()

    def full(self: Path, data: bytes) -> int:
        with self.open("wb") as file:
            file.write(data[:10])
        raise OSError("No space left on device")

    monkeypatch.setattr(Path, "write_bytes", full)
    result = await call(fake, tmp_path, count=20)

    assert result.is_error
    assert "No space left" in result.content[0].text
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.anyio
async def test_an_exchange_rate_has_no_volume(tmp_path: Path) -> None:
    # @AC8
    facts = answer(await call(provider(), tmp_path, ticker="EURUSD=X"))

    assert facts["path"] == str(tmp_path / "charts" / "EURUSD=X.png")
    assert facts["note"] == (
        "There is no volume for these sessions, so no volume panel. " + NO_ZONES
    )


@pytest.mark.anyio
async def test_it_is_read_only_without_an_output_schema(tmp_path: Path) -> None:
    fake = provider()
    server = build_server(
        StockCache(fake, tmp_path, clock=lambda: fake.now),
        Journal(tmp_path / "journal"),
        RISK_CONFIG,
        MARKET_CONFIG,
        SCREEN_CONFIG,
        charts_dir=tmp_path / "charts",
    )
    async with Client(server) as client:
        tools = (await client.list_tools()).tools

    tool = next(t for t in tools if t.name == "render_chart")
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.open_world_hint is True
    assert tool.output_schema is None
    assert tool.input_schema["properties"]["count"]["default"] == 120


async def levels(fake: FakeProvider, assets_dir: Path) -> dict[str, Any]:
    result = await call(fake, assets_dir, "get_support_resistance")
    assert not result.is_error, result.content
    return result.structured_content


def short(zones: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: z[key] for key in ("low", "high", "strength")} for z in zones]


@pytest.mark.anyio
@pytest.mark.parametrize("count", [20, 120, 500])
async def test_the_zones_equal_get_support_resistance(
    tmp_path: Path, count: int
) -> None:
    # @AC2
    # The low on the last dip's ex-dividend date isn't a level (see #109).
    days = sessions("XAMS", 600)
    fake = oscillating_provider(dividends=[Dividend(days[-6], 3.0)])
    fake.histories["ASML.AS"].candles[-6] = stock_candle(days[-6], 87.0)

    facts = answer(await call(fake, tmp_path, count=count))
    content = await levels(fake, tmp_path)

    assert facts["support"] == short(content["support"]) != []
    assert facts["resistance"] == short(content["resistance"]) != []
    assert facts["end"] == content["based_on"]
    assert facts["note"] == content["note"]


@pytest.mark.anyio
async def test_the_drawing_gets_every_zone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # @AC1
    given: list[Any] = []
    draw = server_module.draw_candlestick_chart

    def spy(*arguments: Any) -> bytes:
        given.extend(arguments[4])
        return draw(*arguments)

    monkeypatch.setattr(server_module, "draw_candlestick_chart", spy)
    facts = answer(await call(oscillating_provider(), tmp_path))

    assert [b._asdict() for b in given] == [
        {"side": side, **zone, "within_reach": True}
        for side in ("support", "resistance")
        for zone in facts[side]
    ]


def risen_provider() -> FakeProvider:
    """A range of 90 to 110, then 100 sessions up to 200: the range is far away."""
    fake = oscillating_provider()
    days = sessions("XAMS", 600)
    closes = oscillating(500) + [101.0 + i for i in range(100)]
    fake.histories["ASML.AS"] = History(
        [stock_candle(day, close) for day, close in zip(days, closes, strict=True)],
        [],
        [],
    )
    return fake


@pytest.mark.anyio
async def test_a_far_zone_is_drawn_only_where_the_chart_reaches_it(
    tmp_path: Path,
) -> None:
    # @AC5
    fake = risen_provider()
    content = await levels(fake, tmp_path)
    (zone,) = content["support"]
    assert zone["distance_atr"] < -5

    near = answer(await call(fake, tmp_path, count=20))
    wide = answer(await call(fake, tmp_path, count=500))

    assert near["support"] == wide["support"] == short([zone])
    assert near["note"] == (
        f"{content['note']} The support zone {zone['low']:g}-{zone['high']:g} "
        "is off the chart."
    )
    assert wide["note"] == content["note"]


@pytest.mark.anyio
@pytest.mark.parametrize("cached", [1, 29])
async def test_too_short_a_history_for_zones_is_noted(
    tmp_path: Path, cached: int
) -> None:
    # @AC6
    fake = provider(cached)
    facts = answer(await call(fake, tmp_path))

    assert (facts["support"], facts["resistance"]) == ([], [])
    assert facts["note"].endswith(f" Zones need 30 sessions, {cached} are cached.")
    assert facts["note"].endswith((await levels(fake, tmp_path))["note"])


@pytest.mark.anyio
async def test_a_damaged_events_file_is_an_error_and_keeps_the_old_chart(
    tmp_path: Path,
) -> None:
    fake = provider()
    await call(fake, tmp_path)
    path = tmp_path / "charts" / "ASML.AS.png"
    before = path.read_bytes()
    events = tmp_path / "stocks" / "ASML.AS" / "events.csv"
    events.write_text("Date,Type,Value\nnot a date,dividend,1\n")

    result = await call(fake, tmp_path, count=20)

    assert result.is_error
    assert "The stock cache for ASML.AS can't be read" in result.content[0].text
    assert path.read_bytes() == before
