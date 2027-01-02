"""
The smoke set: the whole MCP server over stdio, the way Claude Code runs it.
The command and arguments come from the project's `.mcp.json`, unchanged, and
`FARTT_ASSETS_DIR` points the server at a temporary folder.

These tests check only what the unit tests can't, since those drive the same
tools in process through `build_server` on a fake provider: that the server
starts from `.mcp.json` and reads its environment, that every tool and prompt
is listed and answers on real data, that the journal outlives the process,
that stdout carries only the protocol, that a bad risk config stops the server
before it serves, and that the operator's reset command runs. What each tool
returns is the unit tests' job.

`test_tools_over_stdio` fills an empty folder from Yahoo, the one run of every
tool against the live provider, so it's marked `network` (it runs with `task
test:integration`); everything else runs offline on the snapshot.

Each tool story adds its tool to `EXPECTED_TOOLS` and its call to `_walk`;
each prompt story its prompt to `EXPECTED_PROMPTS`.
"""

import json
import os
import queue
import signal
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.types import LATEST_PROTOCOL_VERSION, CallToolResult

from fartt.risk_config import RISK_FILE
from tests.integration.config import (
    CHECKED_IN_RISK,
    CONFIG_FILES,
    ROOT,
    copy_configs,
)
from tests.integration.server import (
    RESPONSE_TIMEOUT_S,
    environment,
    running_server,
    server_command,
)
from tests.integration.snapshot import OFFLINE

EXPECTED_TOOLS = [
    "get_candles",
    "get_quote",
    "get_indicators",
    "get_trend",
    "get_support_resistance",
    "record_decision",
    "get_decisions",
    "score_decisions",
    "get_performance",
    "get_analysis_procedure",
    "get_risk_config",
    "plan_trade",
    "settle_positions",
    "get_portfolio",
    "get_checkin_procedure",
    "get_market_regime",
    "get_sector_strength",
    "get_macro_events",
    "get_fundamentals",
    "compare_peers",
    "estimate_value",
    "get_events",
    "get_news",
    "screen",
    "render_chart",
]
EXPECTED_PROMPTS = ["analyze_ticker", "daily_checkin"]
# A server that refuses its config stops before it serves.
START_TIMEOUT_S = 60
# The tools that ask Yahoo every time, or need data the snapshot doesn't hold,
# with what each says when Yahoo is out of reach.
NEEDS_YAHOO: list[tuple[str, dict[str, Any], str]] = [
    ("get_quote", {"ticker": "ASML.AS"}, "data provider is unreachable"),
    ("get_sector_strength", {"ticker": "ASML.AS"}, "IMEU.AS"),
    ("get_fundamentals", {"ticker": "ASML.AS"}, "No fundamentals are cached"),
    ("compare_peers", {"ticker": "ASML.AS"}, "No fundamentals are cached"),
    ("estimate_value", {"ticker": "ASML.AS"}, "No fundamentals are cached"),
    ("get_events", {"ticker": "ASML.AS"}, "data provider is unreachable"),
    ("get_news", {"ticker": "ASML.AS"}, "data provider is unreachable"),
    ("screen", {}, "Neither market could be screened"),
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class _Calls:
    """A client that remembers which tools were called."""

    def __init__(self, client: Client) -> None:
        self.client = client
        self.names: set[str] = set()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        self.names.add(name)
        return await self.client.call_tool(name, arguments)


def _facts(result: CallToolResult, assets_dir: Path) -> dict[str, Any]:
    """Check a `render_chart` answer: facts, an image and the file it saved."""
    assert not result.is_error, result.content
    text, image = result.content
    assert text.type == "text" and image.type == "image"
    assert image.mime_type == "image/png"
    facts = json.loads(text.text)
    path = Path(facts["path"])
    assert path.resolve().parent == (assets_dir / "charts").resolve()
    assert path.read_bytes().startswith(b"\x89PNG")
    return facts


async def _walk(
    connection: Client, assets_dir: Path, *, online: bool
) -> dict[str, Any]:
    """
    List every tool and prompt and call each once on ASML.AS, checking only
    that it answers in its shape; return the call `record_decision` stored.
    Offline, the tools in `NEEDS_YAHOO` must refuse and say why.
    """
    client = _Calls(connection)
    # @issue-221 @AC2
    tools = sorted(tool.name for tool in (await connection.list_tools()).tools)
    assert tools == sorted(EXPECTED_TOOLS)

    # @issue-131 @AC10
    prompts = sorted(p.name for p in (await connection.list_prompts()).prompts)
    assert prompts == sorted(EXPECTED_PROMPTS)
    analysis = await connection.get_prompt("analyze_ticker", {"ticker": "ASML.AS"})
    assert len(analysis.messages) == 1
    assert analysis.messages[0].content.type == "text"
    assert "ASML.AS" in analysis.messages[0].content.text

    # @issue-141 @AC2
    procedure = await client.call_tool("get_analysis_procedure", {"ticker": "ASML.AS"})
    assert not procedure.is_error, procedure.content
    assert procedure.structured_content == {
        "ticker": "ASML.AS",
        "procedure": analysis.messages[0].content.text,
    }

    # @issue-148 @AC5
    checkin = await connection.get_prompt("daily_checkin", {})
    assert len(checkin.messages) == 1
    assert checkin.messages[0].content.type == "text"
    checkin_procedure = await client.call_tool("get_checkin_procedure", {})
    assert not checkin_procedure.is_error, checkin_procedure.content
    assert checkin_procedure.structured_content == {
        "procedure": checkin.messages[0].content.text
    }

    candles = await client.call_tool("get_candles", {"ticker": "ASML.AS", "count": 5})
    assert not candles.is_error, candles.content
    content = candles.structured_content
    assert content["ticker"] == "ASML.AS"
    assert content["exchange"] == "XAMS"
    assert content["columns"] == ["date", "open", "high", "low", "close", "volume"]
    assert len(content["rows"]) == 5

    # @issue-221 @AC4 @issue-165 @issue-166 @issue-191 @issue-192 @issue-194
    # @issue-196 @issue-197 @issue-205
    for name, arguments, why in NEEDS_YAHOO:
        answer = await client.call_tool(name, arguments)
        if online:
            assert not answer.is_error, (name, answer.content)
        else:
            assert answer.is_error, (name, answer.content)
            (message,) = answer.content
            assert message.type == "text"
            assert why in message.text, (name, message.text)

    # @issue-165 @AC6: without its index a market has no state, not an error.
    regime = await client.call_tool("get_market_regime", {})
    assert not regime.is_error, regime.content
    markets = regime.structured_content
    for market in ("us", "europe"):
        if online:
            assert markets[market]["state"] is not None, markets[market]
        else:
            assert markets[market]["state"] is None
            assert markets[market]["note"]

    # @issue-169 @AC1
    events = await client.call_tool("get_macro_events", {"ticker": "ASML.AS"})
    assert not events.is_error, events.content
    assert events.structured_content["window"]["sessions"] == 5
    assert events.structured_content["events"] is not None

    # @issue-221 @AC5 @issue-227 @AC2
    chart = await client.call_tool("render_chart", {"ticker": "ASML.AS"})
    assert _facts(chart, assets_dir)["ticker"] == "ASML.AS"

    indicators = await client.call_tool("get_indicators", {"ticker": "ASML.AS"})
    assert not indicators.is_error, indicators.content
    values = indicators.structured_content
    assert values["ticker"] == "ASML.AS"
    assert values["sma_200"] is not None
    assert len(json.dumps(values)) < 2000

    # @issue-108 @AC9
    trend = await client.call_tool("get_trend", {"ticker": "ASML.AS"})
    assert not trend.is_error, trend.content
    timeframes = trend.structured_content
    assert timeframes["ticker"] == "ASML.AS"
    assert timeframes["weekly"]["sma_200"] is not None
    assert len(json.dumps(timeframes)) < 2000

    # @issue-109 @AC11
    levels = await client.call_tool("get_support_resistance", {"ticker": "ASML.AS"})
    assert not levels.is_error, levels.content
    zones = levels.structured_content
    assert zones["ticker"] == "ASML.AS"
    assert zones["support"] or zones["resistance"]
    assert len(json.dumps(zones)) < 3500

    # @issue-119 @AC9 (a pass: a buy needs a plan since #148)
    decision = await client.call_tool(
        "record_decision",
        {
            "ticker": "ASML.AS",
            "direction": "pass",
            "horizon": 20,
            "reasoning": "Integration check over stdio.",
            "source": "named",
            "signals": [{"name": "trend", "stance": "against"}],
        },
    )
    assert not decision.is_error, decision.content
    entry = decision.structured_content
    assert entry["id"] == 1
    assert entry["ticker"] == "ASML.AS"
    assert entry["benchmark"]["ticker"] == "IWDA.AS"

    # @issue-120 @AC10
    journal = await client.call_tool("get_decisions", {})
    assert not journal.is_error, journal.content
    calls = journal.structured_content
    assert calls["total"] == 1
    read_back = calls["decisions"][0]
    assert read_back["status"] == "open"
    assert read_back["score"] is None
    # @issue-144 @AC13
    assert read_back["position"] is None
    # @issue-167 @AC5: the list sums the regime up, the id gives it in full.
    by_id = await client.call_tool("get_decisions", {"id": entry["id"]})
    assert not by_id.is_error, by_id.content
    (full,) = by_id.structured_content["decisions"]
    assert {key: full[key] for key in entry} == entry

    # @issue-229 @AC6
    call_chart = await client.call_tool("render_chart", {"decision": entry["id"]})
    assert _facts(call_chart, assets_dir)["call"]["id"] == entry["id"]

    # @issue-121 @AC12
    scoring = await client.call_tool("score_decisions", {})
    assert not scoring.is_error, scoring.content
    run = scoring.structured_content
    assert run["scored"] == []
    assert run["not_scored"] == []
    assert run["running"] == 1
    assert run["already_scored"] == 0

    # @issue-122 @AC10
    performance = await client.call_tool("get_performance", {})
    assert not performance.is_error, performance.content
    figures = performance.structured_content
    assert figures["scored"] == 0
    assert figures["open"] == 1
    assert figures["overall"]["calls"] == 0
    assert figures["tickers"] == []

    # @issue-144 @AC13
    settling = await client.call_tool("settle_positions", {})
    assert not settling.is_error, settling.content
    settled = settling.structured_content
    assert settled["filled"] == settled["closed"] == settled["not_settled"] == []
    assert settled["note"]

    # @issue-149 @AC1
    risk = await client.call_tool("get_risk_config", {})
    assert not risk.is_error, risk.content
    config = risk.structured_content
    assert Path(config["source"]).resolve() == (assets_dir / RISK_FILE).resolve()
    assert config["limits"]["max_risk_per_position"] == 0.02
    assert sorted(config["costs"]["exchanges"]) == sorted(
        ["XNYS", "XAMS", "XPAR", "XBRU", "XLIS", "XMIL", "XDUB", "XOSL"]
    )

    # @issue-143 @AC1
    last = zones["last"]
    plan = await client.call_tool(
        "plan_trade",
        {
            "ticker": "ASML.AS",
            "entry": round(last * 0.98, 2),
            "stop": round(last * 0.98 * 0.95, 2),
            "target": round(last * 0.98 * 1.3, 2),
        },
    )
    assert not plan.is_error, plan.content
    sized = plan.structured_content
    assert sized["ticker"] == "ASML.AS"
    assert sized["shares"] >= 1
    assert sized["risk"] <= 0.02 * config["limits"]["starting_capital"]

    # @issue-145 @AC1
    portfolio = await client.call_tool("get_portfolio", {})
    assert not portfolio.is_error, portfolio.content
    held = portfolio.structured_content
    capital = config["limits"]["starting_capital"]
    assert held["totals"]["total_value"] == held["totals"]["cash"] == capital
    assert held["open"] == held["waiting"] == []

    # @issue-221 @AC3
    assert client.names == set(EXPECTED_TOOLS)
    return entry


@pytest.mark.network
@pytest.mark.anyio
async def test_tools_over_stdio(tmp_path: Path) -> None:
    """@issue-221 @AC7"""
    copy_configs(tmp_path)

    async with running_server(tmp_path) as client:
        await _walk(client, tmp_path, online=True)

    assert (tmp_path / "stocks" / "ASML.AS" / "candles.csv").exists()
    assert (tmp_path / "journal" / "decisions.jsonl").exists()


@pytest.mark.anyio
async def test_tools_on_the_snapshot_and_the_journal_after_a_restart(
    seeded_assets: Path,
) -> None:
    """@issue-221 @AC1"""
    async with running_server(seeded_assets, OFFLINE) as client:
        entry = await _walk(client, seeded_assets, online=False)

    # A new process reads the journal the last one wrote, and appends to it.
    async with running_server(seeded_assets, OFFLINE) as client:
        journal = await client.call_tool("get_decisions", {"id": entry["id"]})
        assert not journal.is_error, journal.content
        (read_back,) = journal.structured_content["decisions"]
        assert read_back["recorded_at"] == entry["recorded_at"]
        assert read_back["reasoning"] == entry["reasoning"]

        another = await client.call_tool(
            "record_decision",
            {
                "ticker": "AAPL",
                "direction": "pass",
                "horizon": 20,
                "reasoning": "After a restart.",
                "source": "named",
                "signals": [{"name": "trend", "stance": "against"}],
            },
        )
        assert not another.is_error, another.content
        assert another.structured_content["id"] == entry["id"] + 1


def test_stdout_carries_only_the_protocol(seeded_assets: Path) -> None:
    messages: list[dict[str, Any]] = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "fartt-integration", "version": "0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "get_candles",
                "arguments": {"ticker": "ASML.AS", "count": 2},
            },
        },
        # @issue-131 @AC10
        {"jsonrpc": "2.0", "id": 4, "method": "prompts/list"},
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "prompts/get",
            "params": {"name": "analyze_ticker", "arguments": {"ticker": "ASML.AS"}},
        },
    ]
    process = subprocess.Popen(
        server_command(),
        cwd=ROOT,
        env=environment(seeded_assets, OFFLINE),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        # Its own process group, so a failed test can kill `uv` and the
        # server it started together; killing `uv` alone leaves the
        # server running.
        start_new_session=True,
    )
    try:
        _check_stdout(process, messages)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def _check_stdout(
    process: subprocess.Popen[str], messages: list[dict[str, Any]]
) -> None:
    assert process.stdin is not None and process.stdout is not None

    # Read stdout on a thread: readline() blocks, and a deadline per line
    # keeps a hung server from hanging the test run. None marks the end.
    lines: queue.Queue[str | None] = queue.Queue()
    stdout = process.stdout

    def read_stdout() -> None:
        for line in iter(stdout.readline, ""):
            lines.put(line)
        lines.put(None)

    threading.Thread(target=read_stdout, daemon=True).start()

    received: list[dict[str, Any]] = []

    def next_line() -> str | None:
        try:
            return lines.get(timeout=RESPONSE_TIMEOUT_S)
        except queue.Empty:
            pytest.fail(f"no output within {RESPONSE_TIMEOUT_S} s; got {received}")

    def check(line: str) -> dict[str, Any]:
        try:
            parsed: dict[str, Any] = json.loads(line)
        except json.JSONDecodeError:
            pytest.fail(f"stdout carried a non-JSON line: {line!r}")
        assert parsed.get("jsonrpc") == "2.0", f"not a JSON-RPC message: {line!r}"
        return parsed

    try:
        for message in messages:
            process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()

        # Keep stdin open until the last response: closing it ends the
        # session before a tool call (run on a worker thread) can answer.
        last_id = max(message["id"] for message in messages if "id" in message)
        while not all(
            any(message.get("id") == i for message in received)
            for i in range(1, last_id + 1)
        ):
            line = next_line()
            if line is None:
                pytest.fail(f"server closed stdout early; got {received}")
            received.append(check(line))
    finally:
        process.stdin.close()

    # Then read to the end: output buffered before serving started only
    # reaches stdout when the process exits.
    while (line := next_line()) is not None:
        received.append(check(line))
    process.wait(timeout=30)

    responses = {message["id"]: message for message in received if "id" in message}
    assert set(responses) == {1, 2, 3, 4, 5}
    assert "error" not in responses[3]
    assert responses[3]["result"].get("isError") is not True
    # @issue-131 @AC10 @issue-148 @AC5
    assert [p["name"] for p in responses[4]["result"]["prompts"]] == EXPECTED_PROMPTS
    assert "error" not in responses[5]
    assert len(responses[5]["result"]["messages"]) == 1


def _start_refused(assets_dir: Path) -> subprocess.CompletedProcess[str]:
    """Start the server, send it `initialize`, and wait for it to stop."""
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": LATEST_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "fartt-integration", "version": "0"},
        },
    }
    return subprocess.run(
        server_command(),
        cwd=ROOT,
        check=False,
        env=environment(assets_dir, OFFLINE),
        input=json.dumps(initialize) + "\n",
        capture_output=True,
        text=True,
        timeout=START_TIMEOUT_S,
    )


def _assert_refused(
    run: subprocess.CompletedProcess[str], path: Path, *fragments: str
) -> None:
    """
    The server stopped without serving: a non-zero exit, nothing on stdout
    (not even an answer to `initialize`), and stderr naming the file and
    each fragment.
    """
    assert run.returncode != 0, run.stderr
    assert run.stdout == ""
    assert str(path) in run.stderr, run.stderr
    for fragment in fragments:
        assert fragment in run.stderr, (fragment, run.stderr)


def test_should_not_start_without_a_risk_config(tmp_path: Path) -> None:
    """@issue-149 @AC5 @issue-221 @AC6"""
    copy_configs(tmp_path)
    (tmp_path / RISK_FILE).unlink()

    run = _start_refused(tmp_path)

    _assert_refused(run, tmp_path / RISK_FILE, "doesn't exist", "assets/risk.toml")
    left = {path.name for path in tmp_path.iterdir()}
    assert left == set(CONFIG_FILES) - {RISK_FILE}


def test_should_not_start_on_a_risk_config_it_cannot_accept(
    empty_assets: Path,
) -> None:
    """@issue-149 @AC6 @issue-221 @AC6"""
    path = empty_assets / RISK_FILE
    text = CHECKED_IN_RISK.read_text()
    changed = text.replace("min_reward_to_risk = 2.0", "min_reward_to_risk = 0.5")
    assert changed != text
    path.write_text(changed)

    run = _start_refused(empty_assets)

    _assert_refused(run, path, "limits.min_reward_to_risk", "0.5")


def test_should_run_the_reset_command_on_a_switch_that_has_not_tripped(
    seeded_assets: Path,
) -> None:
    """
    @issue-218: the operator's other entry point starts as a process, reads
    the same assets folder and leaves a switch that isn't tripped alone.
    """
    run = subprocess.run(
        ["uv", "run", "python", "-m", "fartt.kill_switch", "reset"],
        cwd=ROOT,
        check=False,
        env=environment(seeded_assets, OFFLINE),
        capture_output=True,
        text=True,
        timeout=START_TIMEOUT_S,
    )

    assert run.returncode == 1, run.stderr
    assert "tripped" in run.stdout + run.stderr
    assert not (seeded_assets / "journal" / "decisions.jsonl").exists()
