import json
from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import Any, cast

import pandas as pd
import pytest
import yfinance
from curl_cffi.requests import Session
from yfinance import EquityQuery
from yfinance.data import YfData
from yfinance.exceptions import (
    YFPricesMissingError,
    YFRateLimitError,
    YFTzMissingError,
)

from fartt.data import (
    MARKET_CURRENCIES,
    SECTORS,
    Article,
    BalanceSheet,
    Candle,
    CashFlowStatement,
    CompanyEvents,
    CompanyNews,
    Dividend,
    Fundamentals,
    IncomeStatement,
    IndustryListing,
    Listing,
    NoStatements,
    ProviderUnavailable,
    Quote,
    ScreenedStock,
    ScreenFilters,
    Split,
    UnknownIndustry,
    UnknownTicker,
    UnsupportedExchange,
    YFinanceProvider,
)
from fartt.data.yfinance_provider import (
    _EXCHANGES,  # pyright: ignore[reportPrivateUsage]
)

NY = "America/New_York"
COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
    "Dividends",
    "Stock Splits",
]
# NYSE closed (plus margin) for 2026-10-29 at 20:30 UTC.
AFTER_CLOSE = datetime(2026, 10, 29, 21, 0, tzinfo=UTC)
DURING_SESSION = datetime(2026, 10, 29, 20, 0, tzinfo=UTC)


def frame(rows: list[tuple[str, list[float]]], tz: str = NY) -> pd.DataFrame:
    index = pd.DatetimeIndex([pd.Timestamp(day, tz=tz) for day, _ in rows])
    return pd.DataFrame([values for _, values in rows], index=index, columns=COLUMNS)


def row(close: float, dividend: float = 0.0, split: float = 0.0) -> list[float]:
    return [
        close - 0.5,
        close + 0.5,
        close - 1.0,
        close,
        close - 0.1,
        1000.0,
        dividend,
        split,
    ]


class FakeTicker:
    def __init__(
        self,
        history: pd.DataFrame | None = None,
        info: dict[str, Any] | None = None,
        error: Exception | None = None,
        **statements: pd.DataFrame | Exception,
    ) -> None:
        self._statements = statements
        self._history = history if history is not None else frame([])
        self.info = info if info is not None else {}
        self._error = error
        self.calls: list[dict[str, Any]] = []
        self.news: list[dict[str, Any]] | Exception = []
        self.news_calls: list[tuple[int, str]] = []

    def get_news(self, count: int, tab: str) -> list[dict[str, Any]]:
        self.news_calls.append((count, tab))
        if isinstance(self.news, Exception):
            raise self.news
        return self.news

    def _statement(self, name: str) -> pd.DataFrame:
        value = self._statements.get(name, pd.DataFrame())
        if isinstance(value, Exception):
            raise value
        return value

    @property
    def income_stmt(self) -> pd.DataFrame:
        return self._statement("income_stmt")

    @property
    def ttm_income_stmt(self) -> pd.DataFrame:
        return self._statement("ttm_income_stmt")

    @property
    def cash_flow(self) -> pd.DataFrame:
        return self._statement("cash_flow")

    @property
    def ttm_cash_flow(self) -> pd.DataFrame:
        return self._statement("ttm_cash_flow")

    @property
    def balance_sheet(self) -> pd.DataFrame:
        return self._statement("balance_sheet")

    @property
    def quarterly_balance_sheet(self) -> pd.DataFrame:
        return self._statement("quarterly_balance_sheet")

    def history(self, **kwargs: Any) -> pd.DataFrame:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._history


def provider_for(
    ticker: FakeTicker, now: datetime = AFTER_CLOSE
) -> tuple[YFinanceProvider, list[str]]:
    requested: list[str] = []

    def factory(symbol: str) -> FakeTicker:
        requested.append(symbol)
        return ticker

    return YFinanceProvider(ticker_factory=factory, clock=lambda: now), requested


def test_history_requests_split_adjusted_daily_prices() -> None:
    ticker = FakeTicker()
    provider, _ = provider_for(ticker)

    provider.history("AAPL", None)
    provider.history("AAPL", date(2026, 10, 1))

    common = {
        "interval": "1d",
        "auto_adjust": False,
        "actions": True,
    }
    assert ticker.calls == [
        {"period": "max", **common},
        {"start": "2026-10-01", **common},
    ]


def test_history_maps_rows_to_candles_on_the_exchange_date() -> None:
    provider, _ = provider_for(FakeTicker(frame([("2026-10-28", row(10.5))])))

    history = provider.history("AAPL", None)

    assert history.candles == [
        Candle(date(2026, 10, 28), 10.0, 11.0, 9.5, 10.5, 1000.0)
    ]


def test_history_drops_the_forming_session() -> None:
    rows = [("2026-10-28", row(10.0)), ("2026-10-29", row(11.0))]
    provider, _ = provider_for(FakeTicker(frame(rows)), now=DURING_SESSION)

    history = provider.history("AAPL", None)

    assert [c.date for c in history.candles] == [date(2026, 10, 28)]


def test_history_keeps_the_split_of_the_session_still_open() -> None:
    # Yahoo has already rescaled the earlier candles for it.
    rows = [("2026-10-28", row(10.0)), ("2026-10-29", row(11.0, split=10.0))]
    provider, _ = provider_for(FakeTicker(frame(rows)), now=DURING_SESSION)

    history = provider.history("AAPL", None)

    assert [c.date for c in history.candles] == [date(2026, 10, 28)]
    assert history.splits == [Split(date(2026, 10, 29), 10.0)]


def test_history_drops_a_split_announced_for_a_later_day() -> None:
    rows = [("2026-10-29", row(11.0)), ("2026-10-30", row(11.0, split=10.0))]
    provider, _ = provider_for(FakeTicker(frame(rows)), now=DURING_SESSION)

    assert provider.history("AAPL", None).splits == []


def test_history_drops_rows_before_start_and_rows_with_nan_prices() -> None:
    nan_close = row(12.0)
    nan_close[3] = float("nan")
    nan_volume = row(13.0)
    nan_volume[5] = float("nan")
    rows = [
        ("2026-10-26", row(10.0)),
        ("2026-10-27", nan_close),
        ("2026-10-28", nan_volume),
    ]
    provider, _ = provider_for(FakeTicker(frame(rows)))

    history = provider.history("AAPL", date(2026, 10, 27))

    assert [(c.date, c.volume) for c in history.candles] == [(date(2026, 10, 28), 0.0)]


def test_history_extracts_dividends_and_splits() -> None:
    rows = [
        ("2026-10-23", row(10.0, split=0.1)),
        ("2026-10-26", row(11.0, split=4.0)),
        ("2026-10-27", row(12.0, dividend=0.25)),
    ]
    provider, _ = provider_for(FakeTicker(frame(rows)))

    history = provider.history("AAPL", None)

    assert history.dividends == [Dividend(date(2026, 10, 27), 0.25)]
    assert history.splits == [
        Split(date(2026, 10, 23), 0.1),
        Split(date(2026, 10, 26), 4.0),
    ]


def test_history_dates_are_in_the_exchange_time_zone() -> None:
    rows = [("2026-10-28", row(10.0))]
    provider, _ = provider_for(FakeTicker(frame(rows, tz="Europe/Amsterdam")))

    history = provider.history("ASML.AS", None)

    assert [c.date for c in history.candles] == [date(2026, 10, 28)]


def test_unknown_ticker_raises_unknown_ticker() -> None:
    error = YFTzMissingError("NOSUCH")
    provider, _ = provider_for(FakeTicker(error=error))

    with pytest.raises(UnknownTicker):
        provider.history("NOSUCH", None)


def test_missing_prices_after_start_is_an_empty_history() -> None:
    error = YFPricesMissingError("AAPL", "start date cannot be after end date")
    provider, _ = provider_for(FakeTicker(error=error))

    history = provider.history("AAPL", date(2026, 10, 29))

    assert history == ([], [], [])


def test_delisted_ticker_after_start_still_raises() -> None:
    # A ticker delisted or renamed after it was cached must not look like
    # "nothing new" forever.
    provider, _ = provider_for(FakeTicker(error=YFTzMissingError("TWTR")))

    with pytest.raises(UnknownTicker):
        provider.history("TWTR", date(2026, 10, 1))


@pytest.mark.parametrize("error", [YFRateLimitError(), ConnectionError("reset")])
def test_other_errors_raise_provider_unavailable(error: Exception) -> None:
    provider, _ = provider_for(FakeTicker(error=error))

    with pytest.raises(ProviderUnavailable) as raised:
        provider.history("AAPL", None)
    assert raised.value.__cause__ is error


def test_listing_maps_info() -> None:
    info = {"currency": "EUR", "quoteType": "EQUITY", "longName": "ASML Holding N.V."}
    provider, requested = provider_for(FakeTicker(info=info))

    assert provider.listing("asml.as") == Listing(
        "ASML.AS", "ASML Holding N.V.", "EUR", "XAMS"
    )
    assert requested == ["ASML.AS"]


def test_listing_reads_the_first_trade_date_in_the_exchange_time_zone() -> None:
    # 2021-05-24 07:00 UTC, the first session's open in Amsterdam (09:00).
    goog = {
        "currency": "EUR",
        "quoteType": "ETF",
        "firstTradeDateMilliseconds": 1621839600000,
    }
    provider, _ = provider_for(FakeTicker(info=goog))
    assert provider.listing("GOOG.AS").first_trade == date(2021, 5, 24)

    # 1980-12-12 14:30 UTC, NYSE's open that day.
    aapl = {
        "currency": "USD",
        "quoteType": "EQUITY",
        "firstTradeDateMilliseconds": 345479400000,
    }
    provider, _ = provider_for(FakeTicker(info=aapl))
    assert provider.listing("AAPL").first_trade == date(1980, 12, 12)


@pytest.mark.parametrize("value", ["missing", "2021", True, None, 10**20])
def test_listing_without_a_usable_first_trade_date_has_none(value: object) -> None:
    info: dict[str, Any] = {"currency": "USD", "quoteType": "EQUITY"}
    if value != "missing":
        info["firstTradeDateMilliseconds"] = value
    provider, _ = provider_for(FakeTicker(info=info))

    assert provider.listing("AAPL").first_trade is None


def test_listing_falls_back_to_short_name() -> None:
    info = {"currency": "USD", "quoteType": "EQUITY", "shortName": "Apple"}
    provider, _ = provider_for(FakeTicker(info=info))

    assert provider.listing("AAPL").name == "Apple"


def test_listing_of_unknown_ticker_raises_unknown_ticker() -> None:
    provider, _ = provider_for(FakeTicker(info={"trailingPegRatio": None}))

    with pytest.raises(UnknownTicker):
        provider.listing("NOSUCH")


def test_unsupported_suffix_is_rejected_before_any_call() -> None:
    provider, requested = provider_for(FakeTicker())

    with pytest.raises(UnsupportedExchange):
        provider.listing("VOD.L")
    with pytest.raises(UnsupportedExchange):
        provider.history("VOD.L", None)
    assert requested == []


def test_yfinance_raises_instead_of_logging() -> None:
    import yfinance

    YFinanceProvider()

    assert yfinance.config.debug.hide_exceptions is False


class HTTPError(OSError):
    """Stands in for curl_cffi's HTTPError: it carries the response."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP Error {status_code}")
        self.response = type("Response", (), {"status_code": status_code})()


def test_http_404_means_unknown_ticker() -> None:
    provider, _ = provider_for(FakeTicker(error=HTTPError(404)))

    with pytest.raises(UnknownTicker):
        provider.history("NOSUCH", None)


def test_other_http_errors_mean_unavailable() -> None:
    provider, _ = provider_for(FakeTicker(error=HTTPError(503)))

    with pytest.raises(ProviderUnavailable):
        provider.history("AAPL", None)


QUOTE_INFO: dict[str, Any] = {
    "currency": "USD",
    "quoteType": "EQUITY",
    "regularMarketPrice": 270.5,
    "bid": 270.4,
    "ask": 270.6,
    "regularMarketVolume": 1_000_000,
    "regularMarketTime": int(datetime(2026, 10, 29, 20, 0, tzinfo=UTC).timestamp()),
    "exchangeDataDelayedBy": 0,
}


def test_quote_maps_info() -> None:
    provider, _ = provider_for(FakeTicker(info=QUOTE_INFO))

    assert provider.quote("AAPL") == Quote(
        last=270.5,
        bid=270.4,
        ask=270.6,
        volume=1_000_000.0,
        time=datetime(2026, 10, 29, 20, 0, tzinfo=UTC),
        delay_minutes=0,
    )


def test_zero_or_missing_bid_and_ask_become_none() -> None:
    info = {k: v for k, v in QUOTE_INFO.items() if k != "ask"} | {"bid": 0.0}
    provider, _ = provider_for(FakeTicker(info=info))

    quote = provider.quote("AAPL")

    assert (quote.bid, quote.ask) == (None, None)


def test_quote_of_unknown_ticker_raises_unknown_ticker() -> None:
    provider, _ = provider_for(FakeTicker(info={"trailingPegRatio": None}))

    with pytest.raises(UnknownTicker):
        provider.quote("NOSUCH")


def test_quote_errors_raise_provider_unavailable() -> None:
    class BrokenTicker(FakeTicker):
        @property
        def info(self) -> dict[str, Any]:
            raise ConnectionError("reset")

        @info.setter
        def info(self, value: dict[str, Any]) -> None:
            pass

    provider, _ = provider_for(BrokenTicker())

    with pytest.raises(ProviderUnavailable):
        provider.quote("AAPL")


def test_quote_without_a_time_is_unavailable() -> None:
    info = {k: v for k, v in QUOTE_INFO.items() if k != "regularMarketTime"}
    provider, _ = provider_for(FakeTicker(info=info))

    with pytest.raises(ProviderUnavailable):
        provider.quote("AAPL")


def test_http_404_after_start_still_raises() -> None:
    provider, _ = provider_for(FakeTicker(error=HTTPError(404)))

    with pytest.raises(UnknownTicker):
        provider.history("TWTR", date(2026, 10, 1))


def test_duplicate_session_rows_keep_the_last() -> None:
    # Yahoo sometimes returns a midnight row and a later row for one session.
    index = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-10-28 00:00", tz=NY),
            pd.Timestamp("2026-10-28 15:59", tz=NY),
        ]
    )
    rows = pd.DataFrame([row(10.0), row(11.0)], index=index, columns=COLUMNS)
    provider, _ = provider_for(FakeTicker(rows))

    history = provider.history("AAPL", None)

    assert [(c.date, c.close) for c in history.candles] == [(date(2026, 10, 28), 11.0)]


def twice(first: list[float], later: list[float]) -> pd.DataFrame:
    """Two rows for the session of 2026-10-28, `first` at midnight."""
    return frame([("2026-10-28 00:00", first), ("2026-10-28 15:59", later)])


@pytest.mark.parametrize(
    ("first", "later", "kept"),
    [
        (0.5, 0.0, 0.5),  # @AC1
        (0.0, 0.5, 0.5),  # @AC2
        (0.5, 0.5, 0.5),  # @AC3
        (0.5, 0.6, 0.6),
        (0.5, float("nan"), 0.5),
    ],
)
def test_a_dividend_on_either_row_of_a_session_is_kept_once(
    first: float, later: float, kept: float
) -> None:
    rows = twice(row(10.0, dividend=first), row(11.0, dividend=later))
    provider, _ = provider_for(FakeTicker(rows))

    history = provider.history("AAPL", None)

    assert history.dividends == [Dividend(date(2026, 10, 28), kept)]
    assert history.splits == []
    assert [(c.date, c.close) for c in history.candles] == [(date(2026, 10, 28), 11.0)]


@pytest.mark.parametrize(
    ("first", "later", "kept"),
    [(4.0, 0.0, 4.0), (0.0, 4.0, 4.0), (4.0, 4.0, 4.0), (4.0, 2.0, 2.0)],
)
def test_a_split_on_either_row_of_a_session_is_kept_once(
    first: float, later: float, kept: float
) -> None:  # @AC4
    rows = twice(row(10.0, split=first), row(11.0, split=later))
    provider, _ = provider_for(FakeTicker(rows))

    history = provider.history("AAPL", None)

    assert history.splits == [Split(date(2026, 10, 28), kept)]
    assert history.dividends == []


def test_a_dividend_and_a_split_on_different_rows_are_both_kept() -> None:
    # @AC1 @AC4
    rows = twice(row(10.0, dividend=0.5), row(11.0, split=4.0))
    provider, _ = provider_for(FakeTicker(rows))

    history = provider.history("AAPL", None)

    assert history.dividends == [Dividend(date(2026, 10, 28), 0.5)]
    assert history.splits == [Split(date(2026, 10, 28), 4.0)]


def test_a_frame_without_price_columns_is_unavailable() -> None:
    rows = frame([("2026-10-28", row(10.0))]).drop(columns=["Open"])
    provider, _ = provider_for(FakeTicker(rows))

    with pytest.raises(ProviderUnavailable):
        provider.history("AAPL", None)


def test_tickers_are_normalised_before_the_request() -> None:
    info = {"currency": "EUR", "quoteType": "EQUITY", "longName": "ASML Holding N.V."}
    provider, requested = provider_for(FakeTicker(info=info))

    provider.listing(" asml.as ")

    assert requested == ["ASML.AS"]


@pytest.mark.parametrize(
    ("key", "sector"),
    [
        ("technology", "technology"),
        ("financial-services", "financials"),
        ("healthcare", "health_care"),
        ("consumer-cyclical", "consumer_discretionary"),
        ("consumer-defensive", "consumer_staples"),
        ("energy", "energy"),
        ("industrials", "industrials"),
        ("basic-materials", "materials"),
        ("utilities", "utilities"),
        ("real-estate", "real_estate"),
        ("communication-services", "communication_services"),
    ],
)
def test_listing_maps_yahoos_sector(key: str, sector: str) -> None:
    info = {
        "currency": "EUR",
        "quoteType": "EQUITY",
        "longName": "ASML Holding N.V.",
        "sectorKey": key,
    }
    provider, _ = provider_for(FakeTicker(info=info))

    assert provider.listing("ASML.AS").sector == sector


@pytest.mark.parametrize(
    "value", ["missing", None, "", "conglomerates", 3, ["technology"]]
)
def test_listing_without_a_known_sector_has_none(value: object) -> None:
    info: dict[str, Any] = {"currency": "USD", "quoteType": "EQUITY"}
    if value != "missing":
        info["sectorKey"] = value
    provider, _ = provider_for(FakeTicker(info=info))

    assert provider.listing("AAPL").sector is None


YEARS = ["2025-12-31", "2024-12-31"]  # newest first, as yfinance gives them
INFO = {
    "currency": "EUR",
    "quoteType": "EQUITY",
    "financialCurrency": "EUR",
    "sectorKey": "technology",
    "industryKey": "semiconductors",
    "marketCap": 6400.0,
    "regularMarketPrice": 100.0,
    "totalDebt": 250,
    "totalCash": 150.0,
}


def statement(rows: dict[str, list[float]], ends: list[str]) -> pd.DataFrame:
    """A frame as yfinance builds it: lines as index, period ends as columns."""
    return pd.DataFrame(
        list(rows.values()),
        index=list(rows),
        columns=pd.DatetimeIndex([pd.Timestamp(end) for end in ends]),
    )


def income(ends: list[str], values: list[float]) -> pd.DataFrame:
    labels = [
        "Total Revenue",
        "Gross Profit",
        "Operating Income",
        "EBIT",
        "Normalized EBITDA",
        "Interest Expense",
        "Net Income Common Stockholders",
    ]
    return statement(
        {label: [v + i for v in values] for i, label in enumerate(labels)}, ends
    )


def cash(ends: list[str], values: list[float]) -> pd.DataFrame:
    return statement(
        {
            "Operating Cash Flow": values,
            "Free Cash Flow": [v + 1 for v in values],
        },
        ends,
    )


def sheet(ends: list[str], values: list[float]) -> pd.DataFrame:
    labels = [
        "Common Stock Equity",
        "Current Assets",
        "Current Liabilities",
        "Total Debt",
        "Ordinary Shares Number",
        "Cash Cash Equivalents And Short Term Investments",
    ]
    return statement(
        {label: [v + i for v in values] for i, label in enumerate(labels)}, ends
    )


def statements() -> dict[str, pd.DataFrame]:
    return {
        "income_stmt": income(YEARS, [2000.0, 1000.0]),
        "ttm_income_stmt": income(["2026-09-30"], [3000.0]),
        "cash_flow": cash(YEARS, [200.0, 100.0]),
        "ttm_cash_flow": cash(["2026-09-30"], [300.0]),
        "balance_sheet": sheet(["2025-12-31"], [500.0]),
        "quarterly_balance_sheet": sheet(["2026-09-30", "2026-06-30"], [700.0, 600.0]),
    }


def an_income(ends: date, base: float) -> IncomeStatement:
    return IncomeStatement(
        ends=ends,
        revenue=base,
        gross_profit=base + 1,
        operating_income=base + 2,
        ebit=base + 3,
        ebitda=base + 4,
        interest_expense=base + 5,
        net_income=base + 6,
    )


def a_cash_flow(ends: date, base: float) -> CashFlowStatement:
    return CashFlowStatement(ends=ends, operating=base, free=base + 1)


def a_sheet(ends: date, base: float) -> BalanceSheet:
    return BalanceSheet(
        ends=ends,
        equity=base,
        current_assets=base + 1,
        current_liabilities=base + 2,
        total_debt=base + 3,
        ordinary_shares=base + 4,
        cash=base + 5,
    )


def test_fundamentals_maps_the_statements_oldest_first() -> None:
    provider, _ = provider_for(FakeTicker(info=INFO, **statements()))

    assert provider.fundamentals(" asml.as ") == Fundamentals(
        currency="EUR",
        sector="technology",
        industry="semiconductors",
        market_value=6400.0,
        price=100.0,
        total_debt=250.0,
        cash=150.0,
        income_years=(
            an_income(date(2024, 12, 31), 1000.0),
            an_income(date(2025, 12, 31), 2000.0),
        ),
        income_ttm=an_income(date(2026, 9, 30), 3000.0),
        cash_flow_years=(
            a_cash_flow(date(2024, 12, 31), 100.0),
            a_cash_flow(date(2025, 12, 31), 200.0),
        ),
        cash_flow_ttm=a_cash_flow(date(2026, 9, 30), 300.0),
        yearly_balance_sheets=(a_sheet(date(2025, 12, 31), 500.0),),
        quarterly_balance_sheets=(
            a_sheet(date(2026, 6, 30), 600.0),
            a_sheet(date(2026, 9, 30), 700.0),
        ),
    )


@pytest.mark.parametrize(
    ("with_investments", "cash"), [(20.0, 20.0), (float("nan"), 7.0), (None, 7.0)]
)
def test_cash_falls_back_to_plain_cash(
    with_investments: float | None, cash: float
) -> None:
    lines = {"Common Stock Equity": [5.0], "Cash And Cash Equivalents": [7.0]}
    if with_investments is not None:
        lines["Cash Cash Equivalents And Short Term Investments"] = [with_investments]
    frames = statements() | {"balance_sheet": statement(lines, ["2025-12-31"])}
    provider, _ = provider_for(FakeTicker(info=INFO, **frames))

    (sheet_,) = provider.fundamentals("ASML.AS").yearly_balance_sheets

    assert sheet_.cash == cash
    assert sheet_.ordinary_shares is None


def test_a_missing_or_nan_line_is_none() -> None:
    frames = statements()
    nan = float("nan")
    frames["income_stmt"] = statement(
        {"EBIT": [nan, nan], "Net Income Common Stockholders": [5.0, 4.0]}, YEARS
    )
    info = {k: v for k, v in INFO.items() if k != "totalDebt"}
    provider, _ = provider_for(FakeTicker(info=info, **frames))

    fundamentals = provider.fundamentals("ASML.AS")

    last = fundamentals.income_years[-1]
    assert (last.operating_income, last.ebit, last.net_income) == (None, None, 5.0)
    assert fundamentals.total_debt is None
    provider, _ = provider_for(FakeTicker(info=INFO | {"totalDebt": 0}, **frames))
    assert provider.fundamentals("ASML.AS").total_debt == 0.0


def test_a_column_without_a_mapped_value_is_skipped() -> None:
    frames = statements()
    frames["income_stmt"] = statement(
        {"Total Revenue": [5.0, float("nan")], "Tax Provision": [1.0, 1.0]}, YEARS
    )
    provider, _ = provider_for(FakeTicker(info=INFO, **frames))

    years = provider.fundamentals("ASML.AS").income_years

    assert [y.ends for y in years] == [date(2025, 12, 31)]


def test_no_trailing_statement_isnt_an_outage() -> None:
    error = IndexError("positional indexers are out-of-bounds")
    ticker = FakeTicker(
        info=INFO,
        **(statements() | {"ttm_income_stmt": error, "ttm_cash_flow": error}),
    )
    provider, _ = provider_for(ticker)

    fundamentals = provider.fundamentals("ASML.AS")

    assert fundamentals.income_ttm is None
    assert fundamentals.cash_flow_ttm is None
    assert len(fundamentals.income_years) == 2
    assert len(fundamentals.cash_flow_years) == 2


def test_a_fund_without_statements_raises_no_statements() -> None:
    error = IndexError("positional indexers are out-of-bounds")
    ticker = FakeTicker(
        info={"currency": "USD", "quoteType": "ETF"},
        ttm_income_stmt=error,
        ttm_cash_flow=error,
    )
    provider, _ = provider_for(ticker)

    with pytest.raises(NoStatements):
        provider.fundamentals("SPY")


class NotFound(Exception):
    class response:
        status_code = 404


class InfoRaises(FakeTicker):
    @property
    def info(self) -> dict[str, Any]:
        raise NotFound()

    @info.setter
    def info(self, value: dict[str, Any]) -> None:
        pass


@pytest.mark.parametrize("ticker", [FakeTicker(info={}), InfoRaises()])
def test_fundamentals_of_an_unknown_ticker(ticker: FakeTicker) -> None:
    provider, _ = provider_for(ticker)

    with pytest.raises(UnknownTicker):
        provider.fundamentals("NOPE")


def test_an_error_on_a_statement_is_unavailable() -> None:
    ticker = FakeTicker(info=INFO, income_stmt=YFRateLimitError())
    provider, _ = provider_for(ticker)

    with pytest.raises(ProviderUnavailable):
        provider.fundamentals("ASML.AS")


def test_fundamentals_refuses_another_exchange() -> None:
    provider, requested = provider_for(FakeTicker(info=INFO))

    with pytest.raises(UnsupportedExchange):
        provider.fundamentals("VOD.L")

    assert requested == []


# ASML.AS in Yahoo's summary on 2026-12-31, apart from the ex-dividend date.
EVENTS_INFO: dict[str, Any] = {
    "currency": "EUR",
    "quoteType": "EQUITY",
    "earningsTimestampStart": 1801044000,  # 2027-01-27 10:00 UTC
    "isEarningsDateEstimate": False,
    "earningsTimestamp": 1792000000,  # 2026-10-14 17:46 UTC
    "exDividendDate": 1802044800,  # 2027-02-08 00:00 UTC
}


def test_company_events_maps_info() -> None:  # @AC1
    provider, requested = provider_for(FakeTicker(info=EVENTS_INFO))

    assert provider.company_events(" asml.as ") == CompanyEvents(
        is_fund=False,
        next_earnings=date(2027, 1, 27),
        earnings_estimated=False,
        last_earnings=date(2026, 10, 14),
        ex_dividend=date(2027, 2, 8),
    )
    assert requested == ["ASML.AS"]


def test_event_dates_in_new_york() -> None:  # @AC1
    # 21:30 in New York is the next day in UTC; an ex-dividend date's midnight
    # UTC is the evening before in New York.
    evening = datetime(2027, 1, 29, 2, 30, tzinfo=UTC).timestamp()
    info = EVENTS_INFO | {
        "earningsTimestampStart": evening,
        "earningsTimestamp": evening,
        "isEarningsDateEstimate": True,
    }
    provider, _ = provider_for(FakeTicker(info=info))

    events = provider.company_events("AAPL")

    assert events.next_earnings == date(2027, 1, 28)
    assert events.last_earnings == date(2027, 1, 28)
    assert events.earnings_estimated is True
    assert events.ex_dividend == date(2027, 2, 8)


@pytest.mark.parametrize("value", [None, "soon", True, float("nan"), 1e20])
def test_an_unusable_event_date_is_none(value: object) -> None:  # @AC5
    dates = ("earningsTimestampStart", "earningsTimestamp", "exDividendDate")
    info = EVENTS_INFO | dict.fromkeys(dates, value)
    provider, _ = provider_for(FakeTicker(info=info))

    events = provider.company_events("ASML.AS")

    assert events == CompanyEvents(False, None, False, None, None)


@pytest.mark.parametrize("quote_type", ["ETF", "MUTUALFUND"])
def test_a_fund_has_no_event_dates(quote_type: str) -> None:  # @AC5
    info = {"currency": "EUR", "quoteType": quote_type}
    provider, _ = provider_for(FakeTicker(info=info))

    assert provider.company_events("IWDA.AS") == CompanyEvents(
        True, None, False, None, None
    )


def test_company_events_raises_what_the_other_methods_raise() -> None:  # @AC7
    class Unreachable(FakeTicker):
        @property
        def info(self) -> dict[str, Any]:
            raise YFRateLimitError()

        @info.setter
        def info(self, value: dict[str, Any]) -> None: ...

    unlisted, _ = provider_for(FakeTicker(info={}))
    unreachable, _ = provider_for(Unreachable())

    with pytest.raises(UnknownTicker):
        unlisted.company_events("NOPE")
    with pytest.raises(ProviderUnavailable):
        unreachable.company_events("ASML.AS")
    with pytest.raises(UnsupportedExchange):
        unlisted.company_events("VOD.L")


# The news.

ING_INFO = {"currency": "EUR", "quoteType": "EQUITY", "longName": "ING Groep N.V."}


def news_item(**changes: Any) -> dict[str, Any]:
    """One item as yfinance gives it, with `content`'s fields changed."""
    content: dict[str, Any] = {
        "contentType": "STORY",
        "title": "ING  raises\u00a0its outlook",
        "summary": "Olive &amp; June\nand ING. ",
        "pubDate": "2026-10-28T09:30:00Z",
        "provider": {"displayName": "Reuters", "url": "https://reuters.com/"},
        "canonicalUrl": {"url": "https://reuters.com/ing"},
        "clickThroughUrl": {"url": "https://finance.yahoo.com/ing"},
    }
    return {"id": "1", "content": content | changes}


def with_news(
    news: list[dict[str, Any]] | Exception, info: dict[str, Any] = ING_INFO
) -> FakeTicker:
    ticker = FakeTicker(info=info)
    ticker.news = news
    return ticker


def test_news_maps_yahoos_items() -> None:  # @AC1
    ticker = with_news([news_item(), news_item(summary=None)])
    provider, requested = provider_for(ticker)

    article = Article(
        title="ING raises its outlook",
        summary="Olive & June and ING.",
        source="Reuters",
        published=datetime(2026, 10, 28, 9, 30, tzinfo=UTC),
        link="https://reuters.com/ing",
    )
    assert provider.news(" inga.as ") == CompanyNews(
        "ING Groep N.V.", [article, article._replace(summary=None)]
    )
    assert requested == ["INGA.AS"]
    assert ticker.news_calls == [(200, "news")]


def test_a_publication_time_is_in_utc() -> None:  # @AC1
    provider, _ = provider_for(
        with_news([news_item(pubDate="2026-10-28T09:30:00+02:00")])
    )

    published = provider.news("INGA.AS").articles[0].published

    assert published.isoformat() == "2026-10-28T07:30:00+00:00"


@pytest.mark.parametrize(
    "changes",
    [
        {"title": None},
        {"title": " "},
        {"provider": None},
        {"provider": {"displayName": None}},
        {"pubDate": None},
        {"pubDate": "yesterday"},
        {"pubDate": "2026-10-28T09:30:00"},  # No time zone
        {"canonicalUrl": None},
        {"canonicalUrl": {"url": None}},
    ],
)
def test_an_incomplete_news_item_is_left_out(changes: dict[str, Any]) -> None:
    # @AC1
    items = [news_item(**changes), {"id": "2"}, news_item(title="Kept")]
    provider, _ = provider_for(with_news(items))

    assert [a.title for a in provider.news("INGA.AS").articles] == ["Kept"]


def news_answering(
    monkeypatch: pytest.MonkeyPatch, status: int, body: dict[str, Any]
) -> YFinanceProvider:
    """
    A provider on the real yfinance, whose requests to Yahoo all get this
    answer.

    """

    def request(*args: Any, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            status_code=status, text=json.dumps(body), json=lambda: body
        )

    monkeypatch.setattr(Session, "request", request)
    monkeypatch.setattr(yfinance.Ticker, "info", property(lambda _: ING_INFO))
    data = YfData()  # One for the process: put back what the test changes
    monkeypatch.setattr(data, "_session", data._session)
    monkeypatch.setattr(data, "_cookie_strategy", data._cookie_strategy)
    monkeypatch.setattr(data, "_get_cookie_and_crumb", lambda *_: (None, "basic"))
    return YFinanceProvider()


def news_list(edges: list[Any]) -> dict[str, Any]:
    return {"data": {"lightyearList": {"main": {"edges": edges}}}}


def test_a_listed_stock_without_news_has_no_articles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # @AC5
    provider = news_answering(monkeypatch, 200, news_list([]))

    assert provider.news("INGA.AS") == CompanyNews("ING Groep N.V.", [])


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (500, {"message": "Internal Server Error"}),
        (401, {"finance": {"error": {"code": "Unauthorized"}}}),
        (500, news_list([])),
        (200, {"data": None, "errors": [{"message": "failed"}]}),
        (200, news_list([]) | {"errors": [{"message": "failed"}]}),
        (200, {"data": {"lightyearList": None}}),
        (200, {}),
        # Every item one Yahoo couldn't serve.
        (200, news_list([{"node": {"asset": {"__typename": "AssetError"}}}])),
    ],
)
def test_a_failed_news_list_isnt_no_news(
    monkeypatch: pytest.MonkeyPatch, status: int, body: dict[str, Any]
) -> None:  # @AC8
    provider = news_answering(monkeypatch, status, body)

    with pytest.raises(ProviderUnavailable, match="news list"):
        provider.news("INGA.AS")


def test_news_raises_what_the_other_methods_raise() -> None:  # @AC8
    unlisted, _ = provider_for(with_news([], info={}))
    unreachable, _ = provider_for(with_news(YFRateLimitError()))

    with pytest.raises(UnknownTicker):
        unlisted.news("NOPE")
    with pytest.raises(ProviderUnavailable):
        unreachable.news("INGA.AS")
    with pytest.raises(UnsupportedExchange):
        unlisted.news("VOD.L")


def test_a_404_from_the_news_list_isnt_an_unknown_ticker() -> None:  # @AC8
    error = Exception("HTTP Error 404")
    error.response = SimpleNamespace(status_code=404)  # type: ignore[attr-defined]
    provider, _ = provider_for(with_news(error))

    with pytest.raises(ProviderUnavailable):
        provider.news("INGA.AS")


def test_press_releases_are_read_as_news_is() -> None:  # @AC1
    ticker = with_news([news_item(), {"id": "2"}, news_item(provider=None)])
    provider, requested = provider_for(ticker)

    releases = provider.press_releases(" inga.as ")

    assert releases.name == "ING Groep N.V."
    assert [(a.title, a.source) for a in releases.articles] == [
        ("ING raises its outlook", "Reuters")
    ]
    assert requested == ["INGA.AS"]
    assert ticker.news_calls == [(200, "press releases")]


def test_a_listed_stock_without_press_releases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # @AC6
    provider = news_answering(monkeypatch, 200, news_list([]))

    assert provider.press_releases("INGA.AS") == CompanyNews("ING Groep N.V.", [])


def test_a_failed_press_release_list_isnt_an_empty_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # @AC6
    provider = news_answering(monkeypatch, 500, news_list([]))

    with pytest.raises(ProviderUnavailable, match="press release list"):
        provider.press_releases("INGA.AS")


def test_press_releases_raise_what_news_raises() -> None:  # @AC6
    unlisted, _ = provider_for(with_news([], info={}))
    unreachable, _ = provider_for(with_news(YFRateLimitError()))

    with pytest.raises(UnknownTicker):
        unlisted.press_releases("NOPE")
    with pytest.raises(ProviderUnavailable):
        unreachable.press_releases("INGA.AS")
    with pytest.raises(UnsupportedExchange):
        unlisted.press_releases("VOD.L")


# The screen.

FILTERS = ScreenFilters({"EUR": 2e9, "NOK": 20e9, "USD": 2.5e9}, True, 4, None)
NET_DEBT = "netdebtebitda.lasttwelvemonths"
EBITDA = "ebitda.lasttwelvemonths"


def quote_row(symbol: str, **changes: Any) -> dict[str, Any]:
    """A row of Yahoo's screener."""
    fields: dict[str, Any] = {
        "symbol": symbol,
        "longName": f"{symbol} name",
        "shortName": symbol,
        "currency": "EUR",
        "regularMarketPrice": 100.0,
        "marketCap": 10_000_000_000,
        "averageDailyVolume3Month": 1_000_000,
        "twoHundredDayAverage": 80.0,
        "fiftyTwoWeekChangePercent": 50.0,
    }
    return fields | changes


class FakeScreener:
    """One list of rows per query; a request at offset 0 starts the next one."""

    def __init__(self, *queries: list[dict[str, Any]], shift: int = 0) -> None:
        self._queries = list(queries)
        self._shift = shift  # How much later than asked the second page starts
        self._rows: list[dict[str, Any]] = []
        self.calls: list[tuple[EquityQuery, dict[str, Any]]] = []

    def __call__(self, query: EquityQuery, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((query, kwargs))
        offset = kwargs["offset"]
        if offset == 0:
            self._rows = self._queries.pop(0) if self._queries else []
        start = offset + (self._shift if offset == 225 else 0)
        return {
            "quotes": self._rows[start : start + kwargs["size"]],
            "total": len(self._rows),
        }


def screen_with(screener: Any, **filters: Any) -> list[ScreenedStock]:
    provider = YFinanceProvider(screener=screener)
    return provider.screen("europe", FILTERS._replace(**filters))


def both(*operands: EquityQuery) -> EquityQuery:
    return EquityQuery("and", list(operands))


def either(*operands: EquityQuery) -> EquityQuery:
    return EquityQuery("or", list(operands))


def q(operator: str, field: str, *values: Any) -> EquityQuery:
    return EquityQuery(operator, [field, *values])


def europe_clause() -> EquityQuery:
    return either(
        both(
            q("is-in", "exchange", "AMS", "PAR", "BRU", "LIS", "MIL", "ISE"),
            q("gte", "intradaymarketcap", 2e9),
        ),
        both(q("eq", "exchange", "OSL"), q("gte", "intradaymarketcap", 20e9)),
    )


PROFIT = q("gt", "netincomeis.lasttwelvemonths", 0)


def queries(screener: FakeScreener) -> list[dict[str, Any]]:
    return [query.to_dict() for query, _ in screener.calls]


def test_screen_asks_yahoo_per_market() -> None:
    # @AC2
    europe = FakeScreener()
    us = FakeScreener()

    screen_with(europe)
    YFinanceProvider(screener=us).screen("us", FILTERS)

    assert queries(europe)[0] == both(europe_clause(), PROFIT).to_dict()
    codes = ("NMS", "NGM", "NCM", "NYQ", "ASE", "PCX", "BTS")
    assert (
        queries(us)[0]
        == both(
            both(q("is-in", "exchange", *codes), q("gte", "intradaymarketcap", 2.5e9)),
            PROFIT,
        ).to_dict()
    )
    assert len(europe.calls) == 4
    for _, kwargs in europe.calls + us.calls:
        assert kwargs == {
            "offset": 0,
            "size": 250,
            "sortField": "ticker",
            "sortAsc": True,
        }


def test_screen_asks_for_debt_and_banks() -> None:
    # @AC3
    screener = FakeScreener()

    screen_with(screener)

    banks = q(
        "is-in",
        "industry",
        "Banks\u2014Diversified",
        "Banks\u2014Regional",
        "Insurance\u2014Diversified",
        "Insurance\u2014Life",
        "Insurance\u2014Property & Casualty",
        "Insurance\u2014Reinsurance",
        "Insurance\u2014Specialty",
    )
    over = either(
        both(q("gt", NET_DEBT, 4), q("gt", EBITDA, 0)),
        both(q("lt", NET_DEBT, 0), q("lte", EBITDA, 0)),
    )
    within = either(
        q("lte", NET_DEBT, 4), both(q("gt", NET_DEBT, 4), q("lte", EBITDA, 0))
    )
    assert queries(screener)[1:] == [
        both(europe_clause(), PROFIT, extra).to_dict()
        for extra in (banks, over, within)
    ]


def test_screen_narrows_to_a_sector() -> None:
    # @AC5
    screener = FakeScreener()

    screen_with(screener, sector="health_care")

    clause = {"operator": "EQ", "operands": ["sector", "Healthcare"]}
    assert len(screener.calls) == 4
    for query in queries(screener):
        assert clause in query["operands"]


def test_every_sector_has_a_name_yahoo_knows() -> None:
    for sector in SECTORS:
        screen_with(FakeScreener(), sector=sector)


def test_screen_without_the_profit_filter() -> None:
    screener = FakeScreener()

    screen_with(screener, require_profit=False)

    assert queries(screener)[0] == europe_clause().to_dict()
    assert "netincomeis" not in str(queries(screener))


def test_screen_reads_the_rows() -> None:
    full = quote_row(
        "A2A.MI",
        longName="A2A S.p.A.",
        shortName="A2A",
        regularMarketPrice=2.2,
        marketCap=6_875_730_432,
        averageDailyVolume3Month=8_861_116,
        twoHundredDayAverage=2.31222,
        fiftyTwoWeekChangePercent=-4.9265327,
    )
    bare = {"symbol": "ASML.AS"}
    worthless = quote_row("AD.AS", marketCap=0, longName="")

    stocks = {s.ticker: s for s in screen_with(FakeScreener([full, bare, worthless]))}

    a2a = stocks["A2A.MI"]
    assert a2a[:8] == (
        "A2A.MI",
        "A2A S.p.A.",
        "A2A",
        "EUR",
        2.2,
        6_875_730_432,
        8_861_116,
        2.31222,
    )
    assert a2a.return_1y == pytest.approx(-0.049265327)
    assert stocks["ASML.AS"][1:9] == (None,) * 8
    assert stocks["AD.AS"].market_cap is None
    assert stocks["AD.AS"].name is None


def test_screen_says_how_the_debt_compares() -> None:
    # @AC3
    bank, heavy, light, blank = (
        quote_row(ticker) for ticker in ("INGA.AS", "ORA.PA", "AD.AS", "WKL.AS")
    )
    screener = FakeScreener([bank, heavy, light, blank], [bank], [bank, heavy], [light])

    debts = {s.ticker: s.debt for s in screen_with(screener)}

    assert debts == {
        "INGA.AS": "not_judged",
        "ORA.PA": "over_limit",
        "AD.AS": "within_limit",
        "WKL.AS": "unknown",
    }


def test_screen_keeps_a_stock_missing_from_one_answer() -> None:
    screener = FakeScreener([], [], [], [quote_row("AD.AS")])

    (stock,) = screen_with(screener)

    assert (stock.ticker, stock.debt) == ("AD.AS", "within_limit")


def many(count: int) -> list[dict[str, Any]]:
    return [quote_row(f"T{number:03d}.AS") for number in range(count)]


def test_screen_reads_every_page_once() -> None:
    rows = many(600)
    screener = FakeScreener(rows)

    stocks = screen_with(screener)

    assert [s.ticker for s in stocks] == [r["symbol"] for r in rows]
    assert [kwargs["offset"] for _, kwargs in screener.calls[:3]] == [0, 225, 450]


def test_screen_survives_a_shift_between_pages() -> None:
    rows = many(600)

    stocks = screen_with(FakeScreener(rows, shift=10))

    assert [s.ticker for s in stocks] == [r["symbol"] for r in rows]


def test_screen_leaves_out_tickers_outside_the_universe() -> None:
    rows = [quote_row(ticker) for ticker in ("VOD.L", "^GSPC", "ASML.AS")]

    assert [s.ticker for s in screen_with(FakeScreener(rows))] == ["ASML.AS"]


@pytest.mark.parametrize(
    "second",
    [
        YFRateLimitError(),
        {"quotes": [quote_row("AD.AS")]},
        {"quotes": [], "total": 600},
        {"quotes": [], "total": 300},
    ],
)
def test_screen_is_unavailable_when_a_page_fails(second: object) -> None:
    # @AC7
    def screener(query: EquityQuery, **kwargs: Any) -> dict[str, Any]:
        if kwargs["offset"] == 0:
            return {"quotes": many(250), "total": 600}
        if isinstance(second, Exception):
            raise second
        assert isinstance(second, dict)
        return cast(dict[str, Any], second)

    with pytest.raises(ProviderUnavailable, match="screener"):
        screen_with(screener)


def test_the_exchanges_match_the_markets_currencies() -> None:
    assert {m: tuple(e) for m, e in _EXCHANGES.items()} == MARKET_CURRENCIES


FLOOR = {"EUR": 2e9, "NOK": 20e9, "USD": 2.5e9}


def listings_with(screener: Any, *industries: str) -> list[IndustryListing]:
    provider = YFinanceProvider(screener=screener)
    return provider.industry_listings("europe", industries, FLOOR)


def test_an_industry_is_searched_by_yahoos_own_name() -> None:  # @AC1
    screener = FakeScreener()

    listings_with(screener, "semiconductor-equipment-materials")

    industry = q("eq", "industry", "Semiconductor Equipment & Materials")
    assert queries(screener) == [both(europe_clause(), industry).to_dict()]


def test_industries_are_searched_together() -> None:  # @AC2
    screener = FakeScreener()

    listings_with(screener, "banks-diversified", "banks-regional")

    industry = q("is-in", "industry", "Banks\u2014Diversified", "Banks\u2014Regional")
    assert queries(screener) == [both(europe_clause(), industry).to_dict()]


@pytest.mark.parametrize(
    "key",
    [
        "oil-gas-e-p",
        "reit-hotel-motel",
        "beverages-non-alcoholic",
        "drug-manufacturers-specialty-generic",
        "furnishings-fixtures-appliances",
    ],
)
def test_every_spelling_of_an_industry_is_found(key: str) -> None:
    assert listings_with(FakeScreener(), key) == []


def test_an_industry_yahoo_doesnt_search_is_unknown() -> None:  # @AC6
    screener = FakeScreener()

    with pytest.raises(UnknownIndustry, match="no-such-industry"):
        listings_with(screener, "no-such-industry")

    assert screener.calls == []


def test_an_industrys_listings_are_read() -> None:  # @AC1
    rows = [
        quote_row("BESI.AS", longName="BE Semiconductor Industries N.V."),
        quote_row("VOD.L"),
        {"symbol": "ASM.AS"},
    ]

    assert listings_with(FakeScreener(rows), "semiconductors") == [
        IndustryListing("ASM.AS", None, None, None, None, None),
        IndustryListing(
            "BESI.AS",
            "BE Semiconductor Industries N.V.",
            "EUR",
            100.0,
            10_000_000_000,
            1_000_000,
        ),
    ]


def test_an_industry_search_that_fails_is_unavailable() -> None:  # @AC6
    def screener(query: EquityQuery, **kwargs: Any) -> dict[str, Any]:
        raise YFRateLimitError()

    with pytest.raises(ProviderUnavailable, match="screener"):
        listings_with(screener, "semiconductors")
