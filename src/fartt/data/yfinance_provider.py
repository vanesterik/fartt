import functools
import html
import math
import numbers
import re
import threading
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from typing import Any, Protocol, cast

import pandas as pd
import yfinance
from curl_cffi.requests import Response, Session
from yfinance import EquityQuery
from yfinance.exceptions import YFPricesMissingError, YFTickerMissingError

from fartt.data.provider import (
    NoStatements,
    ProviderUnavailable,
    UnknownIndustry,
    UnknownTicker,
    UnsupportedExchange,
)
from fartt.data.sessions import (
    calendar_for,
    exchange_date,
    newest_closed_session,
    normalise_ticker,
)
from fartt.data.types import (
    Article,
    BalanceSheet,
    Candle,
    CashFlowStatement,
    CompanyEvents,
    CompanyNews,
    Dividend,
    Fundamentals,
    History,
    IncomeStatement,
    IndustryListing,
    Listing,
    MarketName,
    Quote,
    ScreenedDebt,
    ScreenedStock,
    ScreenFilters,
    Sector,
    Split,
)

_PRICES = ("Open", "High", "Low", "Close")
_ACTIONS = ("Dividends", "Stock Splits")
# How many news items to ask for; Yahoo gives at most about 130.
_NEWS_ITEMS = 200
# Yahoo's `quoteType`s that are funds, which don't report earnings.
_FUNDS = ("ETF", "MUTUALFUND")
# Yahoo's `sectorKey` for each sector.
_SECTORS: dict[str, Sector] = {
    "technology": "technology",
    "financial-services": "financials",
    "healthcare": "health_care",
    "consumer-cyclical": "consumer_discretionary",
    "consumer-defensive": "consumer_staples",
    "energy": "energy",
    "industrials": "industrials",
    "basic-materials": "materials",
    "utilities": "utilities",
    "real-estate": "real_estate",
    "communication-services": "communication_services",
}

# The screener's name of each sector.
_SCREENER_SECTORS: dict[Sector, str] = {
    "technology": "Technology",
    "financials": "Financial Services",
    "health_care": "Healthcare",
    "consumer_discretionary": "Consumer Cyclical",
    "consumer_staples": "Consumer Defensive",
    "energy": "Energy",
    "industrials": "Industrials",
    "materials": "Basic Materials",
    "utilities": "Utilities",
    "real_estate": "Real Estate",
    "communication_services": "Communication Services",
}
# Yahoo's codes of each market's exchanges, per currency.
_EXCHANGES: dict[MarketName, dict[str, tuple[str, ...]]] = {
    "us": {"USD": ("NMS", "NGM", "NCM", "NYQ", "ASE", "PCX", "BTS")},
    "europe": {"EUR": ("AMS", "PAR", "BRU", "LIS", "MIL", "ISE"), "NOK": ("OSL",)},
}
# Yahoo's industries; insurance brokers are judged on debt.
_BANKS_AND_INSURERS = (
    "Banks\u2014Diversified",
    "Banks\u2014Regional",
    "Insurance\u2014Diversified",
    "Insurance\u2014Life",
    "Insurance\u2014Property & Casualty",
    "Insurance\u2014Reinsurance",
    "Insurance\u2014Specialty",
)
_PAGE = 250  # Yahoo's maximum
_STEP = 225  # Pages overlap: Yahoo's order shifts a little between requests
_NET_DEBT = "netdebtebitda.lasttwelvemonths"
_EBITDA = "ebitda.lasttwelvemonths"

# Each statement field and the lines of Yahoo's it is read from, the first one
# holding a number.
_INCOME_LINES = {
    "revenue": ("Total Revenue",),
    "gross_profit": ("Gross Profit",),
    "operating_income": ("Operating Income",),
    "ebit": ("EBIT",),
    "ebitda": ("Normalized EBITDA",),
    "interest_expense": ("Interest Expense",),
    "net_income": ("Net Income Common Stockholders",),
}
_CASH_FLOW_LINES = {
    "operating": ("Operating Cash Flow",),
    "free": ("Free Cash Flow",),
}
_BALANCE_SHEET_LINES = {
    "equity": ("Common Stock Equity",),
    "current_assets": ("Current Assets",),
    "current_liabilities": ("Current Liabilities",),
    "total_debt": ("Total Debt",),
    # Not "Share Issued", which includes treasury shares.
    "ordinary_shares": ("Ordinary Shares Number",),
    "cash": (
        "Cash Cash Equivalents And Short Term Investments",
        "Cash And Cash Equivalents",
    ),
}


class YahooTicker(Protocol):
    """The part of `yfinance.Ticker` this module calls."""

    @property
    def info(self) -> dict[str, Any]: ...

    def history(self, **kwargs: Any) -> pd.DataFrame: ...

    def get_news(self, count: int, tab: str) -> list[dict[str, Any]]: ...

    @property
    def income_stmt(self) -> pd.DataFrame: ...

    @property
    def ttm_income_stmt(self) -> pd.DataFrame: ...

    @property
    def cash_flow(self) -> pd.DataFrame: ...

    @property
    def ttm_cash_flow(self) -> pd.DataFrame: ...

    @property
    def balance_sheet(self) -> pd.DataFrame: ...

    @property
    def quarterly_balance_sheet(self) -> pd.DataFrame: ...


def _now() -> datetime:
    return datetime.now(UTC)


class _YahooSession(Session[Response]):
    """
    yfinance's kind of session, keeping the answer to the last request it
    posted. yfinance reads a failed answer from Yahoo's news list as an empty
    list and doesn't hand the answer on, so this is what tells it from no news.

    """

    def __init__(self) -> None:
        super().__init__(impersonate="chrome")
        self._answers = threading.local()  # Tools can run side by side

    def post(self, url: str, **kwargs: Any) -> Response:
        response = super().post(url, **kwargs)
        self._answers.last = response
        return response

    def forget(self) -> None:
        self._answers.last = None

    def answered_no_news(self) -> bool:
        """Whether the last answer was a news list, and one without an item."""
        response: Response | None = getattr(self._answers, "last", None)
        if response is None or response.status_code != 200:
            return False
        try:
            body = _block(cast("object", response.json()))
        except ValueError:
            return False
        stream = _block(_block(body.get("data")).get("lightyearList")).get("main")
        return not body.get("errors") and _block(stream).get("edges") == []


class YFinanceProvider:
    """
    `DataProvider` implementation backed by yfinance -- the only module in
    the project that imports yfinance, so the provider stays swappable for
    Saxo's feed.

    Prices come from `Ticker.history(auto_adjust=False, actions=True)`:
    split-adjusted OHLC, with dividends and splits as separate columns.
    `ticker_factory`, `clock` and `screener` are injectable for tests; `clock`
    returns the current time (UTC) and decides which sessions have closed.

    """

    def __init__(
        self,
        ticker_factory: Callable[[str], YahooTicker] | None = None,
        clock: Callable[[], datetime] = _now,
        screener: Callable[..., dict[str, Any]] = yfinance.screen,
    ) -> None:
        # yfinance keeps one session for all its requests: the last one passed.
        self._session = _YahooSession()
        self._ticker_factory = ticker_factory or functools.partial(
            yfinance.Ticker, session=self._session
        )
        self._clock = clock
        self._screener = screener
        # yfinance logs most failures and returns an empty frame unless told
        # to raise; this module needs the exception to tell an unknown ticker
        # from an unreachable provider. (The per-call raise_errors is
        # deprecated in yfinance 1.7.)
        yfinance.config.debug.hide_exceptions = False

    def listing(self, ticker: str) -> Listing:
        ticker = normalise_ticker(ticker)
        exchange = calendar_for(ticker)
        with _translate_errors(ticker):
            info = self._ticker_factory(ticker).info
        _check_listed(ticker, info)
        return Listing(
            ticker,
            _name(info, ticker),
            str(info["currency"]),
            exchange,
            _first_trade(info, exchange),
            _sector(info),
        )

    def history(self, ticker: str, start: date | None) -> History:
        ticker = normalise_ticker(ticker)
        exchange = calendar_for(ticker)
        window: dict[str, str] = (
            {"period": "max"} if start is None else {"start": start.isoformat()}
        )
        with _translate_errors(ticker):
            try:
                frame = self._ticker_factory(ticker).history(
                    **window,
                    interval="1d",
                    auto_adjust=False,
                    actions=True,
                )
            except YFPricesMissingError:
                if start is None:
                    raise
                # No prices in the window: nothing new since `start`. A
                # missing time zone or HTTP 404 still means the ticker is
                # gone, and is raised as UnknownTicker.
                return History([], [], [])

        missing = [c for c in (*_PRICES, "Volume") if c not in frame.columns]
        if missing and not frame.empty:
            raise ProviderUnavailable(
                f"Yahoo's history for '{ticker}' lacks {', '.join(missing)}"
            )

        now = self._clock()
        newest = newest_closed_session(exchange, now)
        today = exchange_date(exchange, now)
        candles: list[Candle] = []
        dividends: list[Dividend] = []
        splits: list[Split] = []
        for day, values in _rows(frame):
            if start is not None and day < start:
                continue
            # Yahoo rescales the earlier rows as soon as the split's session
            # opens, so the split is kept before that session closes.
            if values["Stock Splits"] and day <= today:
                splits.append(Split(day, values["Stock Splits"]))
            if day > newest:
                continue
            if values["Dividends"]:
                dividends.append(Dividend(day, values["Dividends"]))
            if any(math.isnan(values[column]) for column in _PRICES):
                continue
            volume = values["Volume"]
            candles.append(
                Candle(
                    day,
                    open=values["Open"],
                    high=values["High"],
                    low=values["Low"],
                    close=values["Close"],
                    volume=0.0 if math.isnan(volume) else volume,
                )
            )
        return History(candles, dividends, splits)

    def fundamentals(self, ticker: str) -> Fundamentals:
        ticker = normalise_ticker(ticker)
        calendar_for(ticker)
        with _translate_errors(ticker):
            source = self._ticker_factory(ticker)
            info = source.info
        _check_listed(ticker, info)
        with _translate_errors(ticker):
            income_years = _periods(source.income_stmt, _INCOME_LINES)
            income_ttm = _periods(
                _trailing(lambda: source.ttm_income_stmt), _INCOME_LINES
            )
            cash_years = _periods(source.cash_flow, _CASH_FLOW_LINES)
            cash_ttm = _periods(
                _trailing(lambda: source.ttm_cash_flow), _CASH_FLOW_LINES
            )
            yearly = _periods(source.balance_sheet, _BALANCE_SHEET_LINES)
            quarterly = _periods(source.quarterly_balance_sheet, _BALANCE_SHEET_LINES)

        # Outside the block above, which would turn it into ProviderUnavailable.
        if not any((income_years, income_ttm, cash_years, cash_ttm, yearly, quarterly)):
            raise NoStatements(f"Yahoo has no financial statements for '{ticker}'")
        currency = info.get("financialCurrency")
        industry = info.get("industryKey")
        return Fundamentals(
            currency=currency if isinstance(currency, str) else None,
            sector=_sector(info),
            industry=industry if isinstance(industry, str) else None,
            market_value=_positive(info.get("marketCap")),
            price=_positive(info.get("regularMarketPrice")),
            total_debt=_number(info.get("totalDebt")),
            cash=_number(info.get("totalCash")),
            income_years=tuple(IncomeStatement(**p) for p in income_years),
            income_ttm=IncomeStatement(**income_ttm[-1]) if income_ttm else None,
            cash_flow_years=tuple(CashFlowStatement(**p) for p in cash_years),
            cash_flow_ttm=CashFlowStatement(**cash_ttm[-1]) if cash_ttm else None,
            yearly_balance_sheets=tuple(BalanceSheet(**p) for p in yearly),
            quarterly_balance_sheets=tuple(BalanceSheet(**p) for p in quarterly),
        )

    def quote(self, ticker: str) -> Quote:
        ticker = normalise_ticker(ticker)
        calendar_for(ticker)
        with _translate_errors(ticker):
            info = self._ticker_factory(ticker).info
        last = _positive(info.get("regularMarketPrice"))
        if last is None:
            raise UnknownTicker(f"Yahoo has no quote for '{ticker}'")
        struck = info.get("regularMarketTime")
        if not isinstance(struck, int | float):
            raise ProviderUnavailable(f"Yahoo's quote for '{ticker}' has no time")
        volume = info.get("regularMarketVolume")
        delay = info.get("exchangeDataDelayedBy")
        return Quote(
            last=last,
            bid=_positive(info.get("bid")),
            ask=_positive(info.get("ask")),
            volume=float(volume) if isinstance(volume, int | float) else None,
            time=datetime.fromtimestamp(struck, UTC),
            delay_minutes=delay if isinstance(delay, int) else None,
        )

    def company_events(self, ticker: str) -> CompanyEvents:
        ticker = normalise_ticker(ticker)
        exchange = calendar_for(ticker)
        with _translate_errors(ticker):
            info = self._ticker_factory(ticker).info
        _check_listed(ticker, info)
        next_earnings = _moment(info.get("earningsTimestampStart"))
        last_earnings = _moment(info.get("earningsTimestamp"))
        ex_dividend = _moment(info.get("exDividendDate"))
        return CompanyEvents(
            is_fund=info["quoteType"] in _FUNDS,
            next_earnings=(
                exchange_date(exchange, next_earnings) if next_earnings else None
            ),
            earnings_estimated=info.get("isEarningsDateEstimate") is True,
            last_earnings=(
                exchange_date(exchange, last_earnings) if last_earnings else None
            ),
            # In UTC: Yahoo gives it as midnight UTC, which in New York is the
            # day before.
            ex_dividend=ex_dividend.date() if ex_dividend else None,
        )

    def news(self, ticker: str) -> CompanyNews:
        return self._articles(ticker, "news", "news list")

    def press_releases(self, ticker: str) -> CompanyNews:
        return self._articles(ticker, "press releases", "press release list")

    def _articles(self, ticker: str, tab: str, what: str) -> CompanyNews:
        ticker = normalise_ticker(ticker)
        calendar_for(ticker)
        # The summary first: an unknown ticker gives an empty list, as a stock
        # without news does.
        with _translate_errors(ticker):
            source = self._ticker_factory(ticker)
            info = source.info
        _check_listed(ticker, info)
        unread = f"Yahoo's {what} couldn't be read for '{ticker}'"
        self._session.forget()
        try:
            with _translate_errors(ticker):
                items = source.get_news(count=_NEWS_ITEMS, tab=tab)
        except UnknownTicker as error:
            # The summary lists the ticker, so the 404 is the list's own.
            raise ProviderUnavailable(unread) from error
        if not items and not self._session.answered_no_news():
            raise ProviderUnavailable(unread)
        articles = [article for item in items if (article := _article(item))]
        return CompanyNews(_name(info, ticker), articles)

    def screen(self, market: MarketName, filters: ScreenFilters) -> list[ScreenedStock]:
        # The rows carry no industry and no debt, so each fact is a query of
        # its own.
        clauses = _screen_clauses(market, filters)
        maximum = filters.max_net_debt_to_ebitda
        everything = self._screened(clauses)
        banks = self._screened(
            [*clauses, EquityQuery("is-in", ["industry", *_BANKS_AND_INSURERS])]
        )
        # With an EBITDA of zero or less the ratio's sign flips: a negative one
        # means net debt, a positive one net cash.
        over = self._screened(
            [
                *clauses,
                _either(
                    _both(_above(_NET_DEBT, maximum), _above(_EBITDA, 0)),
                    _both(
                        EquityQuery("lt", [_NET_DEBT, 0]),
                        EquityQuery("lte", [_EBITDA, 0]),
                    ),
                ),
            ]
        )
        within = self._screened(
            [
                *clauses,
                _either(
                    EquityQuery("lte", [_NET_DEBT, maximum]),
                    _both(
                        _above(_NET_DEBT, maximum),
                        EquityQuery("lte", [_EBITDA, 0]),
                    ),
                ),
            ]
        )
        stocks: list[ScreenedStock] = []
        # The union, since Yahoo sometimes leaves a stock out of one answer.
        for symbol, row in (within | over | banks | everything).items():
            if not _in_universe(symbol):
                continue
            debt: ScreenedDebt = (
                "not_judged"
                if symbol in banks
                else "over_limit"
                if symbol in over
                else "within_limit"
                if symbol in within
                else "unknown"
            )
            stocks.append(_screened_stock(symbol, row, debt))
        return sorted(stocks, key=lambda stock: stock.ticker)

    def industry_listings(
        self,
        market: MarketName,
        industries: Sequence[str],
        min_market_cap: Mapping[str, float],
    ) -> list[IndustryListing]:
        names = _industry_names()
        unknown = [key for key in industries if key not in names]
        if unknown:
            raise UnknownIndustry(
                f"Yahoo's search has no industry '{', '.join(unknown)}'"
            )
        rows = self._screened(
            [
                _market_clause(market, min_market_cap),
                _one_of("industry", [names[key] for key in industries]),
            ]
        )
        return [
            _industry_listing(symbol, row)
            for symbol, row in sorted(rows.items())
            if _in_universe(symbol)
        ]

    def _screened(self, clauses: list[EquityQuery]) -> dict[str, dict[str, Any]]:
        """Every row of one query, by symbol, read page by page."""
        query = _both(*clauses)
        rows: dict[str, dict[str, Any]] = {}
        offset = 0
        # Not _translate_errors: a 404 here isn't an unknown ticker.
        try:
            while True:
                answer = self._screener(
                    query,
                    offset=offset,
                    size=_PAGE,
                    sortField="ticker",
                    sortAsc=True,
                )
                quotes, total = answer["quotes"], answer["total"]
                if not quotes and offset < total:
                    raise ValueError(f"the answer stopped at {offset} of {total}")
                rows.update((row["symbol"], row) for row in quotes)
                if offset + _PAGE >= total:
                    return rows
                offset += _STEP
        except Exception as error:
            raise ProviderUnavailable(
                f"Yahoo's screener couldn't answer: {error}"
            ) from error


def _market_clause(
    market: MarketName, min_market_cap: Mapping[str, float]
) -> EquityQuery:
    """The market's exchanges, each with the floor of its currency."""
    return _either(
        *(
            _both(
                _one_of("exchange", codes),
                EquityQuery("gte", ["intradaymarketcap", min_market_cap[currency]]),
            )
            for currency, codes in _EXCHANGES[market].items()
        )
    )


def _one_of(field: str, values: Sequence[str]) -> EquityQuery:
    return EquityQuery("eq" if len(values) == 1 else "is-in", [field, *values])


@functools.cache
def _industry_names() -> dict[str, str]:
    """The search's name of each of Yahoo's `industryKey`s."""
    by_sector = EquityQuery("eq", ["sector", "Technology"]).valid_values["industry"]
    return {
        re.sub("[^a-z0-9]+", "-", name.lower()): name
        for names in by_sector.values()
        for name in names
    }


def _screen_clauses(market: MarketName, filters: ScreenFilters) -> list[EquityQuery]:
    clauses = [_market_clause(market, filters.min_market_cap)]
    if filters.require_profit:
        clauses.append(_above("netincomeis.lasttwelvemonths", 0))
    if filters.sector is not None:
        sector = _SCREENER_SECTORS[filters.sector]
        clauses.append(EquityQuery("eq", ["sector", sector]))
    return clauses


def _above(field: str, value: float) -> EquityQuery:
    return EquityQuery("gt", [field, value])


# EquityQuery refuses an "and" or "or" of one clause, which is that clause.
def _both(*clauses: EquityQuery) -> EquityQuery:
    return clauses[0] if len(clauses) == 1 else EquityQuery("and", list(clauses))


def _either(*clauses: EquityQuery) -> EquityQuery:
    return clauses[0] if len(clauses) == 1 else EquityQuery("or", list(clauses))


def _in_universe(symbol: str) -> bool:
    try:
        calendar_for(normalise_ticker(symbol))
    except UnknownTicker, UnsupportedExchange:
        return False
    return True


def _screened_stock(
    symbol: str, row: dict[str, Any], debt: ScreenedDebt
) -> ScreenedStock:
    change = _number(row.get("fiftyTwoWeekChangePercent"))
    return ScreenedStock(
        ticker=symbol,
        name=_text(row.get("longName")),
        short_name=_text(row.get("shortName")),
        currency=_text(row.get("currency")),
        price=_positive(row.get("regularMarketPrice")),
        market_cap=_positive(row.get("marketCap")),
        average_volume_3m=_number(row.get("averageDailyVolume3Month")),
        average_200d=_positive(row.get("twoHundredDayAverage")),
        return_1y=None if change is None else change / 100,
        debt=debt,
    )


def _industry_listing(symbol: str, row: dict[str, Any]) -> IndustryListing:
    return IndustryListing(
        ticker=symbol,
        name=_text(row.get("longName")),
        currency=_text(row.get("currency")),
        price=_positive(row.get("regularMarketPrice")),
        market_cap=_positive(row.get("marketCap")),
        average_volume_3m=_number(row.get("averageDailyVolume3Month")),
    )


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _check_listed(ticker: str, info: dict[str, Any]) -> None:
    if "currency" not in info or "quoteType" not in info:
        raise UnknownTicker(f"Yahoo doesn't list '{ticker}'")


def _name(info: dict[str, Any], ticker: str) -> str:
    return str(info.get("longName") or info.get("shortName") or ticker)


def _article(item: dict[str, Any]) -> Article | None:
    # None for an item that lacks anything but a summary.
    content = _block(item.get("content"))
    title = _line(content.get("title"))
    source = _line(_block(content.get("provider")).get("displayName"))
    published = _published(content.get("pubDate"))
    link = _block(content.get("canonicalUrl")).get("url")
    if not (title and source and published and isinstance(link, str) and link):
        return None
    return Article(title, _line(content.get("summary")), source, published, link)


def _block(value: object) -> dict[str, Any]:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _line(value: object) -> str | None:
    # On one line, with Yahoo's HTML entities ("Olive &amp; June") decoded.
    if not isinstance(value, str):
        return None
    return " ".join(html.unescape(value).split()) or None


def _published(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment.astimezone(UTC) if moment.tzinfo else None


def _trailing(read: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    # yfinance takes the first column of an empty table for a trailing
    # statement Yahoo doesn't have, so an absent one is an IndexError.
    try:
        return read()
    except IndexError:
        return pd.DataFrame()


def _periods(
    frame: pd.DataFrame, lines: Mapping[str, tuple[str, ...]]
) -> list[dict[str, Any]]:
    # A frame has Yahoo's lines as its index and the period ends as columns. A
    # column without a single mapped value isn't a period.
    periods: list[dict[str, Any]] = []
    for position, ends in enumerate(pd.DatetimeIndex(frame.columns)):
        column = {str(label): value for label, value in frame.iloc[:, position].items()}
        figures = {
            field: _first_number(column, labels) for field, labels in lines.items()
        }
        if any(value is not None for value in figures.values()):
            periods.append({"ends": ends.date(), **figures})
    return sorted(periods, key=lambda period: period["ends"])


def _first_number(
    column: Mapping[str, object], labels: tuple[str, ...]
) -> float | None:
    numbers_ = (_number(column.get(label)) for label in labels)
    return next((number for number in numbers_ if number is not None), None)


def _number(value: object) -> float | None:
    # A missing figure is left out, None or NaN; 0 is a figure.
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _first_trade(info: dict[str, Any], exchange: str) -> date | None:
    # Yahoo's milliseconds mark the first session's open, so the exchange's
    # own time zone gives its date; in UTC a listing far east of it would
    # land on the day before.
    moment = _moment(info.get("firstTradeDateMilliseconds"), per_second=1000)
    return exchange_date(exchange, moment) if moment else None


def _moment(value: object, per_second: int = 1) -> datetime | None:
    # Yahoo's timestamp as a moment, None for anything that isn't a time.
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        return datetime.fromtimestamp(value / per_second, UTC)
    except OverflowError, OSError, ValueError:
        return None


def _sector(info: dict[str, Any]) -> Sector | None:
    value = info.get("sectorKey")
    return _SECTORS.get(value) if isinstance(value, str) else None


def _positive(value: object) -> float | None:
    # Yahoo reports an unknown price as 0 or leaves it out; neither may
    # reach a spread calculation as a real price.
    if isinstance(value, int | float) and value > 0:
        return float(value)
    return None


def _rows(frame: pd.DataFrame) -> Iterator[tuple[date, dict[str, float]]]:
    # Each row's date is the index's date in its own (the exchange's) time
    # zone, which is the session date. Yahoo sometimes returns two rows for
    # one session (a midnight row and a later one); the later one wins, but a
    # dividend or split only the earlier one holds is kept. They're never added
    # up: the same amount on both rows is one dividend. Missing action columns
    # count as 0.
    frame = frame.sort_index()
    index = pd.DatetimeIndex(frame.index)
    sessions: dict[date, dict[str, float]] = {}
    for position, timestamp in enumerate(index):
        row = {
            str(column): float(value) for column, value in frame.iloc[position].items()
        }
        day = timestamp.date()
        earlier = sessions.get(day)
        for action in _ACTIONS:
            row.setdefault(action, 0.0)
            # Not above 0 is also true of NaN.
            if earlier is not None and not row[action] > 0:
                row[action] = earlier[action]
        sessions[day] = row
    yield from sessions.items()


@contextmanager
def _translate_errors(ticker: str) -> Generator[None]:
    # No yfinance exception leaves this module. A missing ticker is
    # UnknownTicker: yfinance's own error for it (and its subclasses,
    # missing prices or time zone), or Yahoo answering HTTP 404, which is
    # how an unknown symbol surfaces once exceptions aren't hidden. Anything
    # else -- rate limits, network errors, odd responses -- is unavailable.
    try:
        yield
    except YFTickerMissingError as error:
        raise UnknownTicker(f"Yahoo doesn't list '{ticker}'") from error
    except Exception as error:
        if _status_code(error) == 404:
            raise UnknownTicker(f"Yahoo doesn't list '{ticker}'") from error
        raise ProviderUnavailable(
            f"Yahoo Finance couldn't answer for '{ticker}': {error}"
        ) from error


def _status_code(error: Exception) -> int | None:
    # yfinance's HTTP errors come from curl_cffi and carry the response;
    # read it by attribute so this module doesn't import curl_cffi.
    response: object = getattr(error, "response", None)
    status_code: object = getattr(response, "status_code", None)
    return status_code if isinstance(status_code, int) else None
