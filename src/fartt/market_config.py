"""
The operator's market indices and volatility threshold, read from
`market.toml` in the assets folder when the server starts.

As with `risk.toml`, the file holds every value and the code no defaults:
`load_market_config` raises a `MarketConfigError` listing every problem.
Whether Yahoo lists an index isn't checked, so the server starts offline.

"""

from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from fartt.config_file import STRICT, ConfigFileError, read_toml, value_problem
from fartt.data import FX_SUFFIX, UnknownTicker, calendar_for, normalise_ticker

MARKET_FILE = "market.toml"
US_CALENDAR = "XNYS"


def _index(ticker: str) -> str:
    """The ticker normalised, refused when it can't be a market's index."""
    try:
        ticker = normalise_ticker(ticker)
    except UnknownTicker as error:
        raise ValueError(str(error)) from error
    if ticker.endswith(FX_SUFFIX):
        raise ValueError("an exchange rate, not an index")
    return ticker


def _us_index(ticker: str) -> str:
    ticker = _index(ticker)
    if calendar_for(ticker) != US_CALENDAR:
        raise ValueError("not a US ticker")
    return ticker


def _europe_index(ticker: str) -> str:
    ticker = _index(ticker)
    if calendar_for(ticker) == US_CALENDAR:
        raise ValueError("a US ticker, not one on a European exchange")
    return ticker


UsIndex = Annotated[str, AfterValidator(_us_index)]
EuropeIndex = Annotated[str, AfterValidator(_europe_index)]


class Indices(BaseModel):
    model_config = STRICT

    us: UsIndex
    europe: EuropeIndex


class RegimeConfig(BaseModel):
    model_config = STRICT

    high_volatility: Annotated[float, Field(gt=0, lt=1)]
    indices: Indices


class MarketFile(BaseModel):
    """What `market.toml` holds, and all it may hold."""

    model_config = STRICT

    regime: RegimeConfig


class MarketConfig(BaseModel):
    """The file's values and the file they were read from."""

    model_config = ConfigDict(frozen=True)

    source: Path
    regime: RegimeConfig


class MarketConfigError(ConfigFileError):
    what = "market config"


def load_market_config(path: Path) -> MarketConfig:
    """
    Read and check `path`. Raises `MarketConfigError` naming every problem: a
    missing or unreadable file, invalid TOML, a missing or unknown key, a
    value of the wrong type or out of range, or an index on the wrong
    exchange.

    """
    raw = read_toml(path, MARKET_FILE, MarketConfigError)
    try:
        parsed = MarketFile.model_validate(raw)
    except ValidationError as error:
        raise MarketConfigError(
            path, [value_problem(e) for e in error.errors()]
        ) from error
    return MarketConfig(source=path.resolve(), regime=parsed.regime)
