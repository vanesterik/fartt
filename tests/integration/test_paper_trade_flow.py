"""
One paper trade from the call to its score, across the stories it passes
through. Each stage is a new server process on the same assets folder, with the
clock moved on and the stock cache as it stood then, which the unit tests,
holding one server on a fake provider, don't do.

The prices are the snapshot's ASML.AS, cut at each stage's newest session, and
then split 10-for-1 as Yahoo would serve them after a split.
"""

import json
import shutil
from pathlib import Path

import pytest

from tests.integration.server import running_server
from tests.integration.snapshot import PROVIDER_DOWN, SNAPSHOT_DIR

TICKER = "ASML.AS"
# 2 September's low (1423.4) is under the entry: a server that filled on the
# day the buy was recorded would show it. The 3rd fills it, the 14th's low
# (1369.6) stops it out.
PLAN = {"entry": 1425.0, "stop": 1375.0, "target": 1550.0, "valid_for": 5}
SPLIT = "2026-09-10"
RATIO = 10


def _at(moment: str) -> dict[str, str]:
    return {"FARTT_NOW": moment, **PROVIDER_DOWN}


def _cache_up_to(assets_dir: Path, last: str, *, split: bool = False) -> None:
    """The snapshot's stocks as cached after `last`'s close."""
    stocks = assets_dir / "stocks"
    shutil.rmtree(stocks, ignore_errors=True)
    shutil.copytree(SNAPSHOT_DIR / "stocks", stocks)
    for path in stocks.glob("*/*.csv"):
        header, *rows = path.read_text().splitlines()
        rows = [row for row in rows if row[:10] <= last]
        path.write_text("\n".join([header, *rows]) + "\n")
    if split:
        _split(stocks / TICKER)


def _split(folder: Path) -> None:
    """Every cached price in new shares, and the split among the events."""
    candles = folder / "candles.csv"
    header, *rows = candles.read_text().splitlines()
    split_rows: list[str] = []
    for row in rows:
        day, *prices, volume = row.split(",")
        split_rows.append(
            ",".join(
                [
                    day,
                    *(str(float(price) / RATIO) for price in prices),
                    str(float(volume) * RATIO),
                ]
            )
        )
    candles.write_text("\n".join([header, *split_rows]) + "\n")
    events = folder / "events.csv"
    header, *rows = events.read_text().splitlines()
    rows = sorted([*rows, f"{SPLIT},split,{RATIO}.0"])
    events.write_text("\n".join([header, *rows]) + "\n")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_should_trade_a_call_through_a_split_to_its_score(
    empty_assets: Path,
) -> None:
    """
    @issue-195 @issue-216 @issue-217 @issue-219 @issue-223 @issue-225
    @issue-229
    """
    # Recorded while Amsterdam is open on 2 September.
    _cache_up_to(empty_assets, "2026-09-01")
    async with running_server(empty_assets, _at("2026-09-02T10:00:00+00:00")) as client:
        call = await client.call_tool(
            "record_decision",
            {
                "ticker": TICKER,
                "direction": "buy",
                "horizon": 20,
                "reasoning": "Flow across stories.",
                "source": "screen",
                "signals": [{"name": "trend", "stance": "for"}],
                "plan": PLAN,
            },
        )
        assert not call.is_error, call.content
        number = call.structured_content["id"]

        # @issue-223 @AC5: the waiting order already holds the stock.
        again = await client.call_tool("plan_trade", {"ticker": TICKER, **PLAN})
        assert again.is_error
        assert "already in the portfolio" in again.content[0].text

    _cache_up_to(empty_assets, "2026-09-09")
    async with running_server(empty_assets, _at("2026-09-10T06:00:00+00:00")) as client:
        answer = await client.call_tool("get_portfolio", {})
        assert not answer.is_error, answer.content
        before = answer.structured_content
        # @issue-217 @AC1 @AC2
        (fill,) = before["settled"]["filled"]
        assert (fill["session"], fill["price"]) == ("2026-09-03", 1425.0)

    # The same market value, in ten times as many shares.
    _cache_up_to(empty_assets, "2026-09-09", split=True)
    async with running_server(empty_assets, _at("2026-09-10T06:00:00+00:00")) as client:
        answer = await client.call_tool("get_portfolio", {})
        assert not answer.is_error, answer.content
        after = answer.structured_content
        # @issue-216 @AC1 @AC3
        assert after["totals"]["total_value"] == pytest.approx(
            before["totals"]["total_value"], abs=0.02
        )
        assert after["kill_switch"]["tripped"] is False
        (held,) = after["open"]
        assert held["shares"] == before["open"][0]["shares"] * RATIO
        assert (held["entry"], held["stop"], held["target"]) == (142.5, 137.5, 155.0)

    _cache_up_to(empty_assets, "2026-11-04", split=True)
    async with running_server(empty_assets, _at("2026-11-05T12:00:00+00:00")) as client:
        settling = await client.call_tool("settle_positions", {})
        assert not settling.is_error, settling.content
        # @issue-219 @AC3
        (exit_,) = settling.structured_content["closed"]
        assert (exit_["session"], exit_["reason"]) == ("2026-09-14", "stop")
        assert exit_["price"] == pytest.approx(137.5)
        assert exit_["pnl"] == pytest.approx(
            1375.0 - 1425.0 - fill["costs"]["total"] - exit_["costs"]["total"],
            abs=0.02,
        )

        # @issue-219 @AC7 @issue-225 @AC1
        scoring = await client.call_tool("score_decisions", {})
        assert not scoring.is_error, scoring.content
        scored = scoring.structured_content
        assert [score["id"] for score in scored["scored"]] == [number]
        (plan_score,) = scored["plans_scored"]
        assert plan_score["reason"] == "stop"
        assert plan_score["realised_r"] == pytest.approx(-1.0, abs=0.01)

        # @issue-195 @AC7
        performance = await client.call_tool("get_performance", {})
        assert not performance.is_error, performance.content
        figures = performance.structured_content
        assert figures["sources"]["screen"]["buy"]["calls"] == 1
        assert figures["plans"]["plans"] == 1

        # @issue-229 @AC3 @AC5 @AC7
        chart = await client.call_tool("render_chart", {"decision": number})
        assert not chart.is_error, chart.content
        facts = json.loads(chart.content[0].text)
        assert facts["zones_as_of"] == "2026-09-01"
        assert facts["call"]["entry"] == pytest.approx(142.5)
        assert facts["call"]["stop"] == pytest.approx(137.5)
        assert facts["call"]["exit"]["session"] == "2026-09-14"
        assert "split" in facts["note"]

        # @issue-223 @AC6: the position has closed, so the stock is free.
        free = await client.call_tool(
            "plan_trade",
            {"ticker": TICKER, "entry": 133.0, "stop": 128.0, "target": 150.0},
        )
        assert not free.is_error, free.content
