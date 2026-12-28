"""
The operator's market indices, volatility threshold and sector funds, read
from `market.toml` in the assets folder when the server starts.

As with `risk.toml`, the file holds every value and the code no defaults:
`load_market_config` raises a `MarketConfigError` listing every problem.
Whether Yahoo lists an index or fund isn't checked, so the server starts offline.

"""

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, cast

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from fartt.config_file import (
    STRICT,
    ConfigFileError,
    read_toml,
    show,
    value_problem,
)
from fartt.data import (
    FX_SUFFIX,
    SECTORS,
    Sector,
    UnknownTicker,
    calendar_for,
    normalise_ticker,
)

MARKET_FILE = "market.toml"
US_CALENDAR = "XNYS"


def _ticker(ticker: str) -> str:
    """The ticker normalised, refused when it can't be an index or a fund."""
    try:
        ticker = normalise_ticker(ticker)
    except UnknownTicker as error:
        raise ValueError(str(error)) from error
    if ticker.endswith(FX_SUFFIX):
        raise ValueError("an exchange rate, not an index or a fund")
    return ticker


def _us_ticker(ticker: str) -> str:
    ticker = _ticker(ticker)
    if calendar_for(ticker) != US_CALENDAR:
        raise ValueError("not a US ticker")
    return ticker


def _europe_ticker(ticker: str) -> str:
    ticker = _ticker(ticker)
    if calendar_for(ticker) == US_CALENDAR:
        raise ValueError("a US ticker, not one on a European exchange")
    return ticker


UsTicker = Annotated[str, AfterValidator(_us_ticker)]
EuropeTicker = Annotated[str, AfterValidator(_europe_ticker)]


class Indices(BaseModel):
    model_config = STRICT

    us: UsTicker
    europe: EuropeTicker


class RegimeConfig(BaseModel):
    model_config = STRICT

    high_volatility: Annotated[float, Field(gt=0, lt=1)]
    indices: Indices


class SectorFunds[Fund](BaseModel):
    """One market's fund for each sector, in the order of `SECTORS`."""

    model_config = STRICT

    technology: Fund
    financials: Fund
    health_care: Fund
    consumer_discretionary: Fund
    consumer_staples: Fund
    energy: Fund
    industrials: Fund
    materials: Fund
    utilities: Fund
    real_estate: Fund
    communication_services: Fund

    def by_sector(self) -> dict[Sector, Fund]:
        return {sector: getattr(self, sector) for sector in SECTORS}


class SectorsConfig(BaseModel):
    model_config = STRICT

    us: SectorFunds[UsTicker]
    europe: SectorFunds[EuropeTicker]


class MarketFile(BaseModel):
    """What `market.toml` holds, and all it may hold."""

    model_config = STRICT

    regime: RegimeConfig
    sectors: SectorsConfig


class MarketConfig(BaseModel):
    """The file's values and the file they were read from."""

    model_config = ConfigDict(frozen=True)

    source: Path
    regime: RegimeConfig
    sectors: SectorsConfig


class MarketConfigError(ConfigFileError):
    what = "market config"


def load_market_config(path: Path) -> MarketConfig:
    """
    Read and check `path`. Raises `MarketConfigError` naming every problem: a
    missing or unreadable file, invalid TOML, a missing or unknown key, a
    value of the wrong type or out of range, an index or fund on the wrong
    exchange, or one fund for two sectors of a market.

    """
    raw = read_toml(path, MARKET_FILE, MarketConfigError)
    parsed: MarketFile | None = None
    problems: list[str] = []
    try:
        parsed = MarketFile.model_validate(raw)
    except ValidationError as error:
        problems = [value_problem(e) for e in error.errors()]
    problems.extend(_double_funds(raw))
    if problems or parsed is None:
        raise MarketConfigError(path, problems)
    return MarketConfig(
        source=path.resolve(), regime=parsed.regime, sectors=parsed.sectors
    )


def _table(value: object) -> dict[str, object]:
    """`value` when it is a TOML table, else an empty one."""
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _double_funds(raw: Mapping[str, Any]) -> list[str]:
    """
    A problem for each fund standing for a second sector of its market, on the
    raw TOML, so it's reported alongside the per-value problems.

    """
    problems: list[str] = []
    for market, table in _table(raw.get("sectors")).items():
        first: dict[str, str] = {}  # ticker -> the sector it was first given for
        for sector, value in _table(table).items():
            if sector not in SECTORS or not isinstance(value, str):
                continue
            earlier = first.setdefault(value.strip().upper(), sector)
            if earlier != sector:
                problems.append(
                    f"sectors.{market}.{sector} = {show(value)}: "
                    f"already the fund for {earlier}"
                )
    return problems
