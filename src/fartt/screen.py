"""
The short list of stocks worth a full analysis, as pure functions over what the
provider's screener found: the thresholds in EUR, one listing per company and
the order.

The order is price strength over the past year, which isn't a forecast; passing
is a reason to analyse a stock, not to buy it.

"""

from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

from fartt.data import MarketName, ScreenedStock
from fartt.screen_config import ScreenThresholds

MAX_STOCKS = 10  # Listed per market


class ScreenStock(BaseModel):
    """One company that passed, by the listing that stands for it."""

    rank: int = Field(description="1 is the highest one-year return in the market.")
    ticker: str = Field(description="The listing to analyse, in Yahoo's format.")
    name: str = Field(description="The company's name.")
    currency: str = Field(description="The listing's currency.")
    market_cap: int = Field(description="The market cap, in EUR.")
    daily_turnover: int = Field(
        description="The 3-month average volume times the price, in EUR."
    )
    return_1y: float = Field(
        description=(
            "Yahoo's 52-week price change, a fraction, in the listing's currency "
            "without dividends."
        )
    )
    above_200d: float = Field(
        description="The price's distance above its 200-day average, a fraction."
    )
    debt: Literal["within_limit", "not_judged"] = Field(
        description=(
            "within_limit: net debt to EBITDA passed. not_judged: a bank or "
            "insurer, which isn't judged on debt."
        )
    )
    other_listings: list[str] = Field(
        description="The company's other listings that passed, most traded first."
    )
    open_call: int | None = Field(
        description=(
            "The journal id of the newest call not scored yet on this ticker or "
            "one of its other_listings; null without one."
        )
    )


class MarketScreen(BaseModel):
    """One market's list; every field is null when it couldn't be screened."""

    passed: int | None = Field(description="How many companies passed.")
    without_debt_figure: int | None = Field(
        description=(
            "Companies left out for only one reason: no net debt to EBITDA figure."
        )
    )
    stocks: list[ScreenStock] | None = Field(
        description=f"At most {MAX_STOCKS}, highest one-year return first."
    )


class _Listing(NamedTuple):
    """A listing that meets every threshold but debt, with its EUR amounts."""

    market: MarketName
    stock: ScreenedStock
    currency: str
    market_cap: float  # EUR
    turnover: float  # EUR
    return_1y: float
    above_200d: float


def calculate_screen(
    stocks: Mapping[MarketName, Sequence[ScreenedStock]],
    thresholds: ScreenThresholds,
    rates: Mapping[str, float],  # Units of each currency per euro, with EUR at 1.0
    open_calls: Mapping[str, int],  # Each ticker's newest open call id
) -> dict[MarketName, MarketScreen]:
    """
    One list per market given. Companies are compared over all markets given,
    so the listing that stands for one doesn't depend on what is asked for.

    """
    companies: dict[tuple[str, str], list[_Listing]] = {}
    for market, found in stocks.items():
        for stock in found:
            listing = _candidate(market, stock, thresholds, rates)
            if listing is None:
                continue
            # A stock without a full name is a company of its own.
            key = ("name", stock.name) if stock.name else ("ticker", stock.ticker)
            companies.setdefault(key, []).append(listing)

    shown: dict[MarketName, list[tuple[_Listing, list[str]]]] = {m: [] for m in stocks}
    without_figure = dict.fromkeys(stocks, 0)
    for listings in companies.values():
        passing = [
            x for x in listings if x.stock.debt in ("within_limit", "not_judged")
        ]
        if passing:
            chosen = _preferred(passing)
            others = sorted(
                (x for x in passing if x is not chosen),
                key=lambda x: (-x.turnover, x.stock.ticker),
            )
            shown[chosen.market].append((chosen, [x.stock.ticker for x in others]))
        elif all(x.stock.debt == "unknown" for x in listings):
            without_figure[_preferred(listings).market] += 1

    return {
        market: MarketScreen(
            passed=len(passed),
            without_debt_figure=without_figure[market],
            stocks=_ranked(passed, open_calls),
        )
        for market, passed in shown.items()
    }


def _candidate(
    market: MarketName,
    stock: ScreenedStock,
    thresholds: ScreenThresholds,
    rates: Mapping[str, float],
) -> _Listing | None:
    currency, price, average = stock.currency, stock.price, stock.average_200d
    if (
        currency is None
        or currency not in rates
        or price is None
        or average is None
        or stock.market_cap is None
        or stock.average_volume_3m is None
        or stock.return_1y is None
    ):
        return None
    market_cap = stock.market_cap / rates[currency]
    turnover = price * stock.average_volume_3m / rates[currency]
    if (
        market_cap < thresholds.min_market_cap
        or turnover < thresholds.min_daily_turnover
        or (thresholds.require_above_200_day_average and price <= average)
    ):
        return None
    return _Listing(
        market,
        stock,
        currency,
        market_cap,
        turnover,
        stock.return_1y,
        price / average - 1,
    )


def listing_preference(
    currency: str, turnover: float, ticker: str
) -> tuple[bool, float, str]:
    """
    The key whose minimum is the listing that stands for a company: the most
    traded euro one, else the most traded one.

    """
    return (currency != "EUR", -turnover, ticker)


def _preferred(listings: list[_Listing]) -> _Listing:
    return min(
        listings,
        key=lambda x: listing_preference(x.currency, x.turnover, x.stock.ticker),
    )


def _ranked(
    passed: list[tuple[_Listing, list[str]]], open_calls: Mapping[str, int]
) -> list[ScreenStock]:
    strongest = sorted(passed, key=lambda x: (-x[0].return_1y, x[0].stock.ticker))
    return [
        ScreenStock(
            rank=rank,
            ticker=listing.stock.ticker,
            name=listing.stock.name or listing.stock.short_name or listing.stock.ticker,
            currency=listing.currency,
            market_cap=round(listing.market_cap),
            daily_turnover=round(listing.turnover),
            return_1y=round(listing.return_1y, 4),
            above_200d=round(listing.above_200d, 4),
            debt="not_judged" if listing.stock.debt == "not_judged" else "within_limit",
            other_listings=others,
            open_call=max(
                (
                    open_calls[ticker]
                    for ticker in [listing.stock.ticker, *others]
                    if ticker in open_calls
                ),
                default=None,
            ),
        )
        for rank, (listing, others) in enumerate(strongest[:MAX_STOCKS], start=1)
    ]
