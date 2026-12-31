"""
The operator's screening thresholds, read from `screen.toml` in the assets
folder when the server starts.

As with `risk.toml`, the file holds every value and the code no defaults:
`load_screen_config` raises a `ScreenConfigError` listing every problem.

"""

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fartt.config_file import STRICT, ConfigFileError, read_toml, value_problem

SCREEN_FILE = "screen.toml"

Amount = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class ScreenThresholds(BaseModel):
    """What `screen.toml` holds, and all it may hold."""

    model_config = STRICT

    min_market_cap: Amount = Field(description="The smallest market cap, in EUR.")
    min_daily_turnover: Amount = Field(
        description=(
            "The smallest daily turnover, in EUR: the 3-month average volume "
            "times the price."
        )
    )
    require_profit: bool = Field(
        description="Whether net income over the last twelve months must be above 0."
    )
    max_net_debt_to_ebitda: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="The most net debt may be, in years of EBITDA."
    )
    require_above_200_day_average: bool = Field(
        description="Whether the price must be above its 200-day average."
    )


class ScreenConfig(BaseModel):
    """The file's values and the file they were read from."""

    model_config = ConfigDict(frozen=True)

    source: Path
    thresholds: ScreenThresholds


class ScreenConfigError(ConfigFileError):
    what = "screen config"


def load_screen_config(path: Path) -> ScreenConfig:
    """
    Read and check `path`. Raises `ScreenConfigError` naming every problem: a
    missing or unreadable file, invalid TOML, a missing or unknown key, or a
    value of the wrong type or out of range.

    """
    raw = read_toml(path, SCREEN_FILE, ScreenConfigError)
    try:
        thresholds = ScreenThresholds.model_validate(raw)
    except ValidationError as error:
        raise ScreenConfigError(
            path, [value_problem(e) for e in error.errors()]
        ) from error
    return ScreenConfig(source=path.resolve(), thresholds=thresholds)
