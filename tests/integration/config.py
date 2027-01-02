"""
The server reads its config from the assets folder: it refuses to start
without `risk.toml`, `market.toml` or `screen.toml`, and `get_macro_events`
needs `events.toml`. The tests give each folder a copy of the repository's
checked-in files.
"""

import shutil
from pathlib import Path

from fartt.events_config import EVENTS_FILE
from fartt.market_config import MARKET_FILE
from fartt.risk_config import RISK_FILE
from fartt.screen_config import SCREEN_FILE

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (RISK_FILE, MARKET_FILE, SCREEN_FILE, EVENTS_FILE)
CHECKED_IN_RISK = ROOT / "assets" / RISK_FILE


def copy_configs(assets_dir: Path) -> Path:
    """Copy the checked-in config files into `assets_dir`; return it."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    for name in CONFIG_FILES:
        shutil.copy(ROOT / "assets" / name, assets_dir / name)
    return assets_dir
