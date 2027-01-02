"""
From the screen to the analysis of a stock it marks with an open call. The
screen is Yahoo's answer on every call, so this runs only with Yahoo reachable
(`network`, `task test:integration`).
"""

from pathlib import Path

import pytest

from tests.integration.server import running_server


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.network
@pytest.mark.anyio
async def test_should_find_the_open_call_the_screen_marks_on_a_stock(
    empty_assets: Path,
) -> None:
    """
    @issue-195 @AC5

    The screen marks a stock with the open call on another of its listings,
    and its opening text says that the analysis of a stock with an open call
    records no call. The procedure looks for that call with `get_decisions` on
    the ticker the operator picked, so that has to find it.
    """
    async with running_server(empty_assets) as client:
        first = await client.call_tool("screen", {})
        assert not first.is_error, first.content
        listed = [
            stock
            for market in first.structured_content["markets"].values()
            for stock in market["stocks"] or []
            if stock["other_listings"]
        ]
        if not listed:
            pytest.skip("no stock on today's screen has a second listing")
        stock = listed[0]

        call = await client.call_tool(
            "record_decision",
            {
                "ticker": stock["other_listings"][0],
                "direction": "pass",
                "horizon": 20,
                "reasoning": "Open call on the other listing.",
                "source": "screen",
                "signals": [{"name": "trend", "stance": "against"}],
            },
        )
        assert not call.is_error, call.content
        number = call.structured_content["id"]

        second = await client.call_tool("screen", {})
        assert not second.is_error, second.content
        marks = {
            row["ticker"]: row["open_call"]
            for market in second.structured_content["markets"].values()
            for row in market["stocks"] or []
        }
        assert marks[stock["ticker"]] == number

        earlier = await client.call_tool("get_decisions", {"ticker": stock["ticker"]})
        assert not earlier.is_error, earlier.content
        found = [entry["id"] for entry in earlier.structured_content["decisions"]]
        assert number in found, (
            f"screen marks {stock['ticker']} with open call #{number}, but its "
            f"analysis reads no earlier call: {earlier.structured_content}"
        )
