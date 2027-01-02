from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

from fartt.data import (
    BalanceSheet,
    Candle,
    CashFlowStatement,
    CompanyEvents,
    CompanyNews,
    Fundamentals,
    History,
    IncomeStatement,
    IndustryListing,
    Listing,
    MarketName,
    NoStatements,
    ProviderUnavailable,
    Quote,
    ScreenedStock,
    ScreenFilters,
    UnknownIndustry,
    UnknownTicker,
    exchange_date,
    newest_closed_session,
    normalise_ticker,
)
from fartt.journal import (
    BenchmarkClose,
    BenchmarkScore,
    DecisionDraft,
    Exit,
    Expiry,
    Fill,
    Leg,
    PlanScore,
    Reset,
    Score,
    Signal,
)
from fartt.market_config import MARKET_FILE, load_market_config
from fartt.market_regime import RegimeStamp
from fartt.risk_config import RISK_FILE, load_risk_config
from fartt.screen_config import SCREEN_FILE, load_screen_config
from fartt.technical import MovingAverage, Volatility
from fartt.trade_plan import LegCosts, TradePlan, calculate_plan

# The checked-in risk config, which every server under test is built on.
RISK_CONFIG = load_risk_config(
    Path(__file__).resolve().parents[1] / "assets" / RISK_FILE
)
# The checked-in screen config, likewise.
SCREEN_CONFIG = load_screen_config(
    Path(__file__).resolve().parents[1] / "assets" / SCREEN_FILE
)
# The checked-in market config, likewise.
MARKET_CONFIG = load_market_config(
    Path(__file__).resolve().parents[1] / "assets" / MARKET_FILE
)


class FakeProvider:
    """
    In-memory `DataProvider`: serves each ticker's stored `History` the way
    `YFinanceProvider` does -- closed sessions only (judged against `now`),
    from `start` onwards, and each ticker's stored `Quote`. Tests change `now` and the stored histories to
    simulate the next day, a split or an amended candle.

    """

    def __init__(
        self,
        histories: dict[str, History],
        listings: dict[str, Listing],
        now: datetime,
        quotes: dict[str, Quote] | None = None,
    ) -> None:
        self.histories = histories
        self.quotes = quotes or {}
        self.listings = listings
        self.now = now
        self.reachable = True
        self.unreachable: set[str] = set()  # Tickers it can't answer for alone
        self.fail_on_full_history = False
        self.empty_full_history = False  # A full history without any prices
        self.listing_calls: list[str] = []
        self.history_calls: list[tuple[str, date | None]] = []
        self.statements: dict[str, Fundamentals] = {}
        self.fundamentals_calls: list[str] = []
        self.events: dict[str, CompanyEvents] = {}
        self.articles: dict[str, CompanyNews] = {}
        self.releases: dict[str, CompanyNews] = {}
        self.releases_error: Exception | None = None
        self.screens: dict[MarketName, list[ScreenedStock]] = {}
        self.unscreenable: set[MarketName] = set()
        self.screen_calls: list[tuple[MarketName, ScreenFilters]] = []
        self.industry: dict[MarketName, list[IndustryListing]] = {}
        self.known_industry = True
        self.industry_calls: list[
            tuple[MarketName, tuple[str, ...], dict[str, float]]
        ] = []

    def listing(self, ticker: str) -> Listing:
        ticker = normalise_ticker(ticker)
        self.listing_calls.append(ticker)
        self._check(ticker)
        return self.listings[ticker]

    def history(self, ticker: str, start: date | None) -> History:
        ticker = normalise_ticker(ticker)
        self._check(ticker)
        self.history_calls.append((ticker, start))
        if start is None and self.fail_on_full_history:
            raise ProviderUnavailable("Fake provider failed on the full history")
        if start is None and self.empty_full_history:
            return History([], [], [])
        exchange = self.listings[ticker].exchange
        newest = newest_closed_session(exchange, self.now)
        today = exchange_date(exchange, self.now)

        def keep(day: date) -> bool:
            return (start is None or day >= start) and day <= newest

        stored = self.histories[ticker]
        return History(
            [c for c in stored.candles if keep(c.date)],
            [d for d in stored.dividends if keep(d.date)],
            # As the real provider: also the split of a session still open.
            [
                s
                for s in stored.splits
                if (start is None or s.date >= start) and s.date <= today
            ],
        )

    def quote(self, ticker: str) -> Quote:
        ticker = normalise_ticker(ticker)
        self._check(ticker)
        return self.quotes[ticker]

    def fundamentals(self, ticker: str) -> Fundamentals:
        ticker = normalise_ticker(ticker)
        self._check(ticker)
        self.fundamentals_calls.append(ticker)
        if ticker not in self.statements:
            raise NoStatements(f"Fake provider has no statements for '{ticker}'")
        return self.statements[ticker]

    def company_events(self, ticker: str) -> CompanyEvents:
        ticker = normalise_ticker(ticker)
        self._check(ticker)
        return self.events[ticker]

    def news(self, ticker: str) -> CompanyNews:
        ticker = normalise_ticker(ticker)
        self._check(ticker)
        return self.articles[ticker]

    def press_releases(self, ticker: str) -> CompanyNews:
        ticker = normalise_ticker(ticker)
        self._check(ticker)
        if self.releases_error is not None:
            raise self.releases_error
        return self.releases.get(ticker, CompanyNews(ticker, []))

    def screen(self, market: MarketName, filters: ScreenFilters) -> list[ScreenedStock]:
        self.screen_calls.append((market, filters))
        if not self.reachable or market in self.unscreenable:
            raise ProviderUnavailable("Fake provider is unreachable")
        return list(self.screens.get(market, []))

    def industry_listings(
        self,
        market: MarketName,
        industries: Sequence[str],
        min_market_cap: Mapping[str, float],
    ) -> list[IndustryListing]:
        self.industry_calls.append((market, tuple(industries), dict(min_market_cap)))
        if not self.known_industry:
            raise UnknownIndustry(f"Fake provider has no industry {industries}")
        if not self.reachable or market in self.unscreenable:
            raise ProviderUnavailable("Fake provider is unreachable")
        return list(self.industry.get(market, []))

    def _check(self, ticker: str) -> None:
        if not self.reachable or ticker in self.unreachable:
            raise ProviderUnavailable("Fake provider is unreachable")
        if ticker not in self.listings:
            raise UnknownTicker(f"Fake provider doesn't list '{ticker}'")


def stock_candle(day: date, close: float = 100.0, volume: float = 1000.0) -> Candle:
    """A daily candle for `day` around `close`."""
    return Candle(day, close - 0.5, close + 1.0, close - 1.0, close, volume)


def screened_stock(ticker: str, **changes: Any) -> ScreenedStock:
    """A large, liquid, rising listing of `ticker`, with `changes`."""
    currency = "NOK" if ticker.endswith(".OL") else "EUR" if "." in ticker else "USD"
    fields: dict[str, Any] = {
        "ticker": ticker,
        "name": f"{ticker} name",
        "short_name": None,
        "currency": currency,
        "price": 100.0,
        "market_cap": 100e9,
        "average_volume_3m": 1_000_000.0,
        "average_200d": 80.0,
        "return_1y": 0.5,
        "debt": "within_limit",
    }
    return ScreenedStock(**(fields | changes))


def industry_listing(ticker: str, **changes: Any) -> IndustryListing:
    """A listing an industry search finds, with `screened_stock`'s figures."""
    stock = screened_stock(ticker)
    fields = {name: getattr(stock, name) for name in IndustryListing._fields}
    return IndustryListing(**(fields | changes))


def regime_stamp(**changes: Any) -> RegimeStamp:
    """Europe, risk-off as of 2026-10-29, with `changes`."""
    fields: dict[str, Any] = {
        "market": "europe",
        "high_volatility": 0.25,
        "state": "risk_off",
        "ticker": "IMEU.AS",
        "name": "iShares Core MSCI Europe UCITS ETF",
        "currency": "EUR",
        "based_on": date(2026, 10, 29),
        "close": 85.05,
        "sma_200": MovingAverage(
            value=90.0, price_vs="below", distance=-0.055, slope="falling", days=12
        ),
        "volatility": Volatility(value=0.18, high=False),
        "is_current": True,
    }
    return RegimeStamp(**(fields | changes))


def decision_draft(**changes: Any) -> DecisionDraft:
    """
    A call on ASML.AS on 2026-10-29's close, with `changes`; recorded at 21:00
    UTC on its `decision_session`, after the close.

    """
    session: date = changes.get("decision_session", date(2026, 10, 29))
    fields: dict[str, Any] = {
        "recorded_at": datetime.combine(session, time(21, 0), UTC),
        "ticker": "ASML.AS",
        "currency": "EUR",
        "exchange": "XAMS",
        "direction": "buy",
        "horizon": 20,
        "reasoning": "Trend up, support holding.",
        "signals": [
            Signal(name="trend", stance="for", note="up, aligned"),
            Signal(name="rsi", stance="against"),
        ],
        "decision_session": date(2026, 10, 29),
        "close": 612.4,
        "horizon_ends": date(2026, 11, 26),
        "benchmark": BenchmarkClose(
            ticker="IWDA.AS", currency="EUR", session=date(2026, 10, 29), close=101.25
        ),
    }
    return DecisionDraft(**(fields | changes))


def decision_score(decision_id: int, **changes: Any) -> Score:
    """A score for call `decision_id` (ASML.AS 612.4 -> 640, IWDA 101.25 -> 104)."""
    fields: dict[str, Any] = {
        "decision_id": decision_id,
        "scored_at": datetime(2026, 11, 27, 9, 0, tzinfo=UTC),
        "start": Leg(session=date(2026, 10, 29), close=612.4),
        "end": Leg(session=date(2026, 11, 26), close=640.0),
        "dividends": 0.0,
        "return_": 0.045069,
        "benchmark": BenchmarkScore(
            ticker="IWDA.AS",
            start=Leg(session=date(2026, 10, 29), close=101.25),
            end=Leg(session=date(2026, 11, 26), close=104.0),
            return_=0.02716,
        ),
        "excess_return": 0.017909,
        "right": True,
    }
    return Score(**(fields | changes))


def buy_plan(**changes: Any) -> TradePlan:
    """A plan on ASML.AS made on 2026-10-29's close: entry 600, stop 580, target 680."""
    arguments: dict[str, Any] = {
        "ticker": "ASML.AS",
        "currency": "EUR",
        "exchange_code": "XAMS",
        "based_on": date(2026, 10, 29),
        "last_close": 612.4,
        "atr": 15.0,
        "entry": 600.0,
        "stop": 580.0,
        "target": 680.0,
        "valid_for": 5,
        "rate": None,
        "rate_session": None,
        "rate_is_current": True,
        "portfolio_value": RISK_CONFIG.limits.starting_capital,
        "limits": RISK_CONFIG.limits,
        "costs": RISK_CONFIG.costs,
    }
    return calculate_plan(**(arguments | changes))


SETTLED_AT = datetime(2026, 11, 3, 21, 0, tzinfo=UTC)
LEG_COSTS = LegCosts(
    commission=3.0, slippage=0.6, conversion=0.0, tax=0.0, fee=0.0, total=3.6
)


def fill_line(decision_id: int, **changes: Any) -> Fill:
    """A fill of call `decision_id` at 600 on 2026-10-30."""
    fields: dict[str, Any] = {
        "decision_id": decision_id,
        "settled_at": SETTLED_AT,
        "session": date(2026, 10, 30),
        "price": 600.0,
        "at_open": False,
        "shares": 2,
        "rate": None,
        "value": 1200.0,
        "costs": LEG_COSTS,
    }
    return Fill(**(fields | changes))


def expiry_line(decision_id: int, **changes: Any) -> Expiry:
    """The expiry of call `decision_id`'s order on 2026-11-05."""
    fields: dict[str, Any] = {
        "decision_id": decision_id,
        "settled_at": SETTLED_AT,
        "session": date(2026, 11, 5),
    }
    return Expiry(**(fields | changes))


def exit_line(decision_id: int, **changes: Any) -> Exit:
    """An exit of call `decision_id` at the 580 stop on 2026-11-02."""
    fields: dict[str, Any] = {
        "decision_id": decision_id,
        "settled_at": SETTLED_AT,
        "session": date(2026, 11, 2),
        "reason": "stop",
        "price": 580.0,
        "at_open": False,
        "slippage": 0.0,
        "rate": None,
        "value": 1160.0,
        "costs": LEG_COSTS,
        "dividends": 0.0,
        "pnl": -47.2,
    }
    return Exit(**(fields | changes))


def reset_line(**changes: Any) -> Reset:
    """A reset after 2026-11-05's close, of a switch that tripped on 2026-11-03."""
    fields: dict[str, Any] = {
        "reset_at": datetime(2026, 11, 5, 22, 0, tzinfo=UTC),
        "session": date(2026, 11, 5),
        "total_value": 8300.0,
        "peak": 10000.0,
        "drawdown": 0.17,
        "tripped_on": date(2026, 11, 3),
        "note": "gap on ASML",
    }
    return Reset(**(fields | changes))


def plan_score_line(decision_id: int, **changes: Any) -> PlanScore:
    """A score of call `decision_id`'s position, stopped out on 2026-11-02."""
    fields: dict[str, Any] = {
        "decision_id": decision_id,
        "scored_at": datetime(2026, 11, 3, 9, 0, tzinfo=UTC),
        "return_": -0.03924,
        "benchmark": BenchmarkScore(
            ticker="IWDA.AS",
            start=Leg(session=date(2026, 10, 29), close=101.25),
            end=Leg(session=date(2026, 11, 2), close=102.0),
            return_=0.007407,
        ),
        "excess_return": -0.046647,
        "hit": False,
        "realised_r": -0.988,
        "reason": "stop",
        "holding_sessions": 2,
    }
    return PlanScore(**(fields | changes))


MILLION = 1_000_000.0
_YEARS = tuple(date(year, 12, 31) for year in (2022, 2023, 2024, 2025))
_TTM = date(2026, 9, 30)
# The example company, in millions: the four fiscal years and the trailing year.
_INCOME: dict[str, tuple[list[float | None], float | None]] = {
    "revenue": ([1000, 1200, 1320, 1500], 1600),
    "gross_profit": ([500, 600, 660, 750], 832),
    "operating_income": ([250, 300, 330, 390], 432),
    "ebit": ([260, 310, 340, 400], 440),
    "ebitda": ([300, 350, 380, 450], 500),
    "interest_expense": ([20, 20, 20, 40], None),
    "net_income": ([150, 240, 250, 300], 320),
}
_CASH_FLOW: dict[str, tuple[list[float | None], float | None]] = {
    "operating": ([260, 300, 320, 360], 400),
    "free": ([180, 200, 220, 270], 288),
}


def _millions(amount: float | None) -> float | None:
    return None if amount is None else amount * MILLION


def income_years(**lines: list[float | None]) -> tuple[IncomeStatement, ...]:
    """The example's four fiscal years, `lines` (in millions) replacing rows."""
    rows = {name: years for name, (years, _) in _INCOME.items()} | lines
    return tuple(
        IncomeStatement(
            ends=ends,
            **{name: _millions(values[i]) for name, values in rows.items()},
        )
        for i, ends in enumerate(_YEARS)
    )


def income_ttm(**lines: float | None) -> IncomeStatement:
    """The example's trailing year, `lines` (in millions) replacing figures."""
    values = {name: ttm for name, (_, ttm) in _INCOME.items()} | lines
    return IncomeStatement(
        ends=_TTM, **{name: _millions(value) for name, value in values.items()}
    )


def cash_flow_years(**lines: list[float | None]) -> tuple[CashFlowStatement, ...]:
    rows = {name: years for name, (years, _) in _CASH_FLOW.items()} | lines
    return tuple(
        CashFlowStatement(
            ends=ends,
            **{name: _millions(values[i]) for name, values in rows.items()},
        )
        for i, ends in enumerate(_YEARS)
    )


def cash_flow_ttm(**lines: float | None) -> CashFlowStatement:
    values = {name: ttm for name, (_, ttm) in _CASH_FLOW.items()} | lines
    return CashFlowStatement(
        ends=_TTM, **{name: _millions(value) for name, value in values.items()}
    )


def balance_sheet(ends: date = _TTM, **lines: float | None) -> BalanceSheet:
    values: dict[str, float | None] = {
        "equity": 1000,
        "current_assets": 660,
        "current_liabilities": 440,
        "total_debt": 250,
    } | lines
    return BalanceSheet(
        ends=ends, **{name: _millions(value) for name, value in values.items()}
    )


def yearly_sheets(**lines: list[float | None]) -> tuple[BalanceSheet, ...]:
    """A sheet per fiscal year of the example, `lines` (in millions) replacing rows."""
    rows: dict[str, list[float | None]] = {
        "equity": [600, 700, 800, 900],
        "total_debt": [240] * 4,
        "cash": [140] * 4,
        "ordinary_shares": [64] * 4,
    } | lines
    return tuple(
        BalanceSheet(
            ends=ends,
            **{name: _millions(values[i]) for name, values in rows.items()},
        )
        for i, ends in enumerate(_YEARS)
    )


def stock_fundamentals(**changes: Any) -> Fundamentals:
    """The example company as the provider gives it, with `changes`."""
    fields: dict[str, Any] = {
        "currency": "EUR",
        "sector": "technology",
        "industry": "semiconductors",
        "market_value": 6400 * MILLION,
        "price": 100.0,
        "total_debt": 250 * MILLION,
        "cash": 150 * MILLION,
        "income_years": income_years(),
        "income_ttm": income_ttm(),
        "cash_flow_years": cash_flow_years(),
        "cash_flow_ttm": cash_flow_ttm(),
        "yearly_balance_sheets": (
            balance_sheet(
                date(2025, 12, 31),
                equity=900,
                current_assets=600,
                current_liabilities=400,
                total_debt=240,
            ),
        ),
        "quarterly_balance_sheets": (
            BalanceSheet(ends=date(2026, 6, 30)),
            balance_sheet(),
        ),
    }
    return Fundamentals(**(fields | changes))
