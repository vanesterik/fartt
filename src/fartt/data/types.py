from collections.abc import Mapping
from datetime import date, datetime
from typing import Literal, NamedTuple, get_args

from pydantic import BaseModel, ConfigDict

# The eleven sectors, the same ones for every market.
Sector = Literal[
    "technology",
    "financials",
    "health_care",
    "consumer_discretionary",
    "consumer_staples",
    "energy",
    "industrials",
    "materials",
    "utilities",
    "real_estate",
    "communication_services",
]
SECTORS: tuple[Sector, ...] = get_args(Sector)

MarketName = Literal["us", "europe"]

# The currencies a market's exchanges trade in, which a screen needs a rate for.
MARKET_CURRENCIES: dict[MarketName, tuple[str, ...]] = {
    "us": ("USD",),
    "europe": ("EUR", "NOK"),
}

# How a screened stock's net debt to EBITDA compares with the threshold; banks
# and insurers aren't judged on it.
ScreenedDebt = Literal["within_limit", "over_limit", "unknown", "not_judged"]


class Candle(NamedTuple):
    """
    One trading session's split-adjusted OHLCV candle. Prices are not
    adjusted for dividends: they are what traded, once splits are accounted
    for, so support levels, stops and limit orders can use them directly.

    """

    date: date  # The trading session, in the exchange's own calendar
    open: float
    high: float
    low: float
    close: float
    volume: float


class Dividend(NamedTuple):
    date: date  # Ex-dividend date
    amount: float  # Per share, in the ticker's currency


class Split(NamedTuple):
    date: date
    ratio: float  # New shares per old share: 4.0 for 4-for-1, 0.1 for 1-for-10


class History(NamedTuple):
    """Candles and the events between them, each list in ascending date order."""

    candles: list[Candle]
    dividends: list[Dividend]
    splits: list[Split]


class Listing(NamedTuple):
    ticker: str
    name: str
    currency: str  # ISO 4217, e.g. "EUR"
    exchange: str  # The exchange_calendars code, e.g. "XAMS"
    # The first session it traded, in the exchange's calendar; None when the
    # provider doesn't say.
    first_trade: date | None = None
    sector: Sector | None = None  # None when the provider gives none


class Quote(NamedTuple):
    """
    The latest quote. `bid`, `ask` and `volume` are `None` when the provider
    doesn't know them, never 0, so a spread is never computed from a
    missing price.

    """

    last: float
    bid: float | None
    ask: float | None
    volume: float | None  # Today's volume so far
    time: datetime  # When the quote was struck, UTC
    delay_minutes: int | None


class CompanyEvents(NamedTuple):
    """
    When a company reports and goes ex-dividend; each date is `None` when the
    provider has none. Earnings dates are in the exchange's time zone.

    """

    is_fund: bool
    next_earnings: date | None
    earnings_estimated: bool  # Whether `next_earnings` is an estimate
    # The last report for some stocks, the next one for others.
    last_earnings: date | None
    ex_dividend: date | None  # The next one or the last


class Article(NamedTuple):
    """One news item; only `summary` can be missing."""

    title: str
    summary: str | None
    source: str  # The publisher's name
    published: datetime  # UTC
    link: str  # The publisher's own page


class CompanyNews(NamedTuple):
    """The articles the provider lists for a stock, in no promised order."""

    name: str  # The company's name
    articles: list[Article]


class ScreenFilters(NamedTuple):
    """What the provider's screener filters on."""

    min_market_cap: Mapping[str, float]  # Per currency of MARKET_CURRENCIES, in it
    require_profit: bool
    max_net_debt_to_ebitda: float
    sector: Sector | None


class ScreenedStock(NamedTuple):
    """One listing a screen found; a figure the provider leaves out is `None`."""

    ticker: str
    name: str | None  # The full company name, the same for each listing
    short_name: str | None
    currency: str | None
    price: float | None
    market_cap: float | None  # In `currency`, as `price` and `average_200d`
    average_volume_3m: float | None  # Shares a day
    average_200d: float | None
    return_1y: float | None  # A fraction, without dividends
    debt: ScreenedDebt


class IndustryListing(NamedTuple):
    """One listing an industry search found; a figure left out is `None`."""

    ticker: str
    name: str | None  # The full company name, the same for each listing
    currency: str | None
    price: float | None
    market_cap: float | None  # In `currency`, as `price`
    average_volume_3m: float | None  # Shares a day


class _Statement(BaseModel):
    # Pydantic, not a NamedTuple: the statements are nested and cached as JSON.
    # Every figure is None when the provider leaves it out, never 0.
    model_config = ConfigDict(frozen=True)


class IncomeStatement(_Statement):
    """One period of an income statement, in the reporting currency."""

    ends: date
    revenue: float | None = None
    gross_profit: float | None = None
    operating_income: float | None = None
    ebit: float | None = None
    ebitda: float | None = None
    interest_expense: float | None = None
    net_income: float | None = None  # What is left for ordinary shareholders


class CashFlowStatement(_Statement):
    """One period of a cash flow statement, in the reporting currency."""

    ends: date
    operating: float | None = None
    free: float | None = None


class BalanceSheet(_Statement):
    """One balance sheet, in the reporting currency."""

    ends: date
    equity: float | None = None
    current_assets: float | None = None
    current_liabilities: float | None = None
    total_debt: float | None = None
    # Outstanding at that date, which Yahoo restates for later splits.
    ordinary_shares: float | None = None
    # With short-term investments, or plain cash when that line is missing.
    cash: float | None = None


class Fundamentals(_Statement):
    """A company's statements and summary; each tuple is oldest first."""

    currency: str | None = None  # The reporting currency
    sector: Sector | None = None
    industry: str | None = None  # Yahoo's industryKey
    market_value: float | None = None  # In the listing's currency, as `price`
    price: float | None = None
    total_debt: float | None = None
    cash: float | None = None
    income_years: tuple[IncomeStatement, ...] = ()
    income_ttm: IncomeStatement | None = None
    cash_flow_years: tuple[CashFlowStatement, ...] = ()
    cash_flow_ttm: CashFlowStatement | None = None
    yearly_balance_sheets: tuple[BalanceSheet, ...] = ()
    quarterly_balance_sheets: tuple[BalanceSheet, ...] = ()
