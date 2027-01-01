from collections.abc import Mapping, Sequence
from datetime import date
from typing import Protocol

from fartt.data.types import (
    CompanyEvents,
    CompanyNews,
    Fundamentals,
    History,
    IndustryListing,
    Listing,
    MarketName,
    Quote,
    ScreenedStock,
    ScreenFilters,
)


class UnknownTicker(Exception):
    """The provider doesn't list this ticker."""


class ProviderUnavailable(Exception):
    """
    The provider couldn't answer: a network failure, a rate limit or an
    unexpected response. Callers outside the data layer catch this instead
    of a library's own exceptions.

    """


class NoStatements(Exception):
    """
    The provider lists the ticker but has no financial statements for it: a
    fund, an index.

    """


class UnknownIndustry(Exception):
    """The provider's search has no such industry."""


class UnsupportedExchange(ValueError):
    """The ticker's suffix names an exchange outside the universe."""


class DataProvider(Protocol):
    """
    Structural interface for stock market data.

    `YFinanceProvider` (`yfinance_provider.py`) is the implementation; tests
    use a fake. Tickers use Yahoo's format: `AAPL` for a US listing,
    `ASML.AS` for Euronext Amsterdam. A future Saxo provider translates its
    own symbols to it.

    Every method raises `UnsupportedExchange` for a suffix outside the
    universe, `UnknownTicker` for a ticker the provider doesn't list, and
    `ProviderUnavailable` when it can't answer.

    """

    def listing(self, ticker: str) -> Listing: ...

    def history(self, ticker: str, start: date | None) -> History:
        """
        Return split-adjusted daily candles with the dividends and splits
        between them: the full history when `start` is `None`, otherwise
        from `start` onwards, inclusive.

        Only closed sessions are returned (see `sessions.py`); the session
        still in progress is never included.

        """
        ...

    def quote(self, ticker: str) -> Quote: ...

    def fundamentals(self, ticker: str) -> Fundamentals:
        """
        Return the company's financial statements and summary. Raises
        `NoStatements` for a listed ticker that has none.

        """
        ...

    def company_events(self, ticker: str) -> CompanyEvents:
        """Return the company's earnings and ex-dividend dates."""
        ...

    def news(self, ticker: str) -> CompanyNews:
        """
        Return the company's name and every article the provider lists for it,
        of any date. A listed stock without news has no articles.

        """
        ...

    def press_releases(self, ticker: str) -> CompanyNews:
        """
        Return the company's name and every press release the provider lists for
        it, of any date, many of them other companies'. Raises what `news`
        raises.

        """
        ...

    def screen(self, market: MarketName, filters: ScreenFilters) -> list[ScreenedStock]:
        """
        Return the stocks of the market that pass every filter but debt, each
        with how its debt compares; only tickers of the universe. Raises
        `ProviderUnavailable` when any part can't be read, never a partial
        list.

        """
        ...

    def industry_listings(
        self,
        market: MarketName,
        industries: Sequence[str],  # Yahoo's industryKey: "banks-regional"
        min_market_cap: Mapping[str, float],  # Per currency of MARKET_CURRENCIES
    ) -> list[IndustryListing]:
        """
        Return the listings of the market in any of the industries, worth at
        least the floor of their currency; only tickers of the universe, sorted
        by ticker. Raises `UnknownIndustry` when any industry isn't in the
        search's list, and `ProviderUnavailable` when any part can't be read,
        never a partial list.

        """
        ...
