from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
import pytest
from yfinance.exceptions import (
    YFPricesMissingError,
    YFRateLimitError,
    YFTzMissingError,
)

from fartt.data import (
    BalanceSheet,
    Candle,
    CashFlowStatement,
    CompanyEvents,
    Dividend,
    Fundamentals,
    IncomeStatement,
    Listing,
    NoStatements,
    ProviderUnavailable,
    Quote,
    Split,
    UnknownTicker,
    UnsupportedExchange,
    YFinanceProvider,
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
