"""
Starting the server the way Claude Code does: the command and arguments come
from the project's `.mcp.json`, unchanged, and `FARTT_ASSETS_DIR` points it at
a temporary folder.
"""

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import Client, StdioServerParameters

from tests.integration.config import ROOT

# Per response; also the MCP client's read timeout, which defaults to none.
RESPONSE_TIMEOUT_S = 120


def server_command() -> list[str]:
    server = json.loads((ROOT / ".mcp.json").read_text())["mcpServers"]["fartt"]
    return [server["command"], *server["args"]]


def environment(
    assets_dir: Path, settings: dict[str, str] | None = None
) -> dict[str, str]:
    return {**os.environ, "FARTT_ASSETS_DIR": str(assets_dir), **(settings or {})}


@asynccontextmanager
async def running_server(
    assets_dir: Path, settings: dict[str, str] | None = None
) -> AsyncIterator[Client]:
    command, *args = server_command()
    params = StdioServerParameters(
        command=command,
        args=args,
        cwd=str(ROOT),
        env=environment(assets_dir, settings),
    )
    async with Client(params, read_timeout_seconds=RESPONSE_TIMEOUT_S) as client:
        yield client
