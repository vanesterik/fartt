"""
A company's figures worked out from its financial statements: the fiscal
years, the current period, profitability, growth, debt and valuation. Every
amount is in whole units of the reporting currency, every ratio to 4 decimals,
and a figure that isn't there is None with a reason, never 0.

The current period is the trailing twelve months, judged per statement: used
only when it ends on or after the last fiscal year and holds net income (or
free cash flow), else the last fiscal year. Equity and the current assets and
liabilities come from the newest balance sheet that reports equity; debt and
cash from the provider's summary.

The warning signs follow fixed rules on the figures the answer shows; they're
listed, never added up to a verdict, and a rule that can't be judged gives no
sign. Pure functions, no I/O.

"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

from fartt.data import (
    BalanceSheet,
    Candle,
    CashFlowStatement,
    Fundamentals,
    IncomeStatement,
    Split,
    fx_pair,
)
from fartt.scoring import RATE_DECIMALS

Kind = Literal["bank", "insurer", "other"]
Basis = Literal["ttm", "fiscal_year"]

SignName = Literal[
    "falling_profit",
    "falling_revenue",
    "cheap_on_falling_business",
    "loss",
    "negative_free_cash_flow",
    "profit_without_cash",
    "high_debt",
    "thin_interest_cover",
    "negative_equity",
]

MAX_YEARS = 4
RATIO_DECIMALS = 4

# The warning signs' thresholds: choices, not shown to predict returns.
LOW_PE = 12  # A P/E below this is low
HIGH_DEBT = 4  # Net debt above this many times EBITDA is high
THIN_INTEREST_COVER = 2  # EBIT covering interest fewer times than this is thin
FALLING_YEARS = 2  # Fiscal years in a row that count as falling
CASH_YEARS = 3  # Fiscal years over which profit is compared with cash
DEBT_MISMATCH = 2  # The summary's debt against the balance sheet's, either way

_HIGH_DEBT_SECTORS = ("utilities", "real_estate")

NOT_REPORTED = "not reported by Yahoo"
TOO_FEW_YEARS = "too few fiscal years"
BANK_OR_INSURER = "not meaningful for a bank or insurer"
A_LOSS = "not meaningful: a loss"
NO_REVENUE = "not meaningful: no revenue"
NO_EQUITY = "not meaningful: equity is zero or negative"
NO_EBITDA = "not meaningful: EBITDA is zero or negative"
NO_INTEREST = "not meaningful: no interest expense"
NO_LIABILITIES = "not meaningful: no current liabilities"
UNKNOWN_CURRENCY = "the reporting currency isn't known"

# What a bank's or insurer's statements can't say anything about.
_NOT_FOR_BANKS = {
    "years": ("free_cash_flow", "operating_margin"),
    "current": ("free_cash_flow", "operating_margin"),
    "profitability": ("gross_margin", "operating_margin"),
    "debt": ("net_debt", "net_debt_to_ebitda", "current_ratio", "interest_cover"),
    "valuation": ("enterprise_value", "ev_to_ebitda", "fcf_yield"),
}


class CurrentFigures(BaseModel):
    revenue: int | None = Field(description="Total revenue")
    operating_income: int | None = Field(description="Operating income")
    net_income: int | None = Field(description="What is left for ordinary shareholders")
    free_cash_flow: int | None = Field(description="Free cash flow")
    operating_margin: float | None = Field(description="Operating income over revenue")
    net_margin: float | None = Field(description="Net income over revenue")


class YearFigures(CurrentFigures):
    ends: date = Field(description="The fiscal year's end")


class Profitability(BaseModel):
    gross_margin: float | None = Field(description="Gross profit over revenue")
    operating_margin: float | None = Field(description="Operating income over revenue")
    net_margin: float | None = Field(description="Net income over revenue")
    return_on_equity: float | None = Field(description="Net income over equity")


class Growth(BaseModel):
    revenue_1y: float | None = Field(
        description="Last fiscal year's revenue against the one before"
    )
    revenue_3y: float | None = Field(
        description="Yearly average revenue growth over three years"
    )
    net_income_1y: float | None = Field(
        description="Last fiscal year's net income against the one before"
    )
    net_income_3y: float | None = Field(
        description="Yearly average net income growth over three years"
    )


class Debt(BaseModel):
    total_debt: int | None = Field(description="Debt, by Yahoo's summary")
    cash: int | None = Field(description="Cash, by Yahoo's summary")
    net_debt: int | None = Field(description="Debt less cash")
    net_debt_to_ebitda: float | None = Field(
        description="Net debt over Yahoo's normalised EBITDA"
    )
    debt_to_equity: float | None = Field(description="Debt over equity")
    current_ratio: float | None = Field(
        description="Current assets over current liabilities"
    )
    interest_cover: float | None = Field(
        description="EBIT over interest expense, last fiscal year"
    )


class Valuation(BaseModel):
    market_value: int | None = Field(description="Shares times the last close")
    enterprise_value: int | None = Field(description="Market value plus net debt")
    pe: float | None = Field(description="Market value over net income")
    pb: float | None = Field(description="Market value over equity")
    ev_to_ebitda: float | None = Field(description="Enterprise value over EBITDA")
    fcf_yield: float | None = Field(description="Free cash flow over market value")


class StatementPeriod(BaseModel):
    basis: Basis | None = Field(
        description="ttm (trailing twelve months) or fiscal_year"
    )
    ends: date | None = Field(description="Where the period ends")


class MissingFigure(BaseModel):
    field: str = Field(description="The null figure, as block.field")
    reason: str = Field(description="Why it's null")


class WarningSign(BaseModel):
    sign: SignName = Field(description="The rule that holds")
    detail: str = Field(description="The numbers behind it")


@dataclass(frozen=True)
class FundamentalFigures:
    kind: Kind
    years: list[YearFigures]
    current: CurrentFigures
    profitability: Profitability
    growth: Growth
    debt: Debt
    valuation: Valuation
    income: StatementPeriod
    cash_flow: StatementPeriod
    balance_sheet: date | None
    rate_session: date | None
    rate_warning: str | None
    missing: list[MissingFigure]
    signs: list[WarningSign]
    note: str | None


class _Value(NamedTuple):
    amount: float | None
    reason: str | None = None  # Why there's no amount


class _Rates(NamedTuple):
    value: _Value  # The market value in the reporting currency
    session: date | None
    warning: str | None


def rate_pairs(reporting: str | None, listing: str) -> list[str]:
    """The exchange rates that convert the market value, the listing's first."""
    if reporting is None or reporting == listing:
        return []
    return [p for p in (fx_pair(listing), fx_pair(reporting)) if p is not None]


def listed_shares(data: Fundamentals) -> float | None:
    """The number of shares behind the market value, as fetched."""
    if data.market_value is None or data.price is None:
        return None
    return data.market_value / data.price


def split_factor(splits: Sequence[Split], fetched_on: date) -> float:
    """What the splits after the fetch multiply a number of shares by."""
    factor = 1.0
    for split in splits:
        if split.date > fetched_on:
            factor *= split.ratio
    return factor


def calculate_fundamentals(
    data: Fundamentals,
    fetched_on: date,
    close: Candle,
    listing_currency: str,
    splits: Sequence[Split],
    rates: Mapping[str, Sequence[Candle]],
) -> FundamentalFigures:
    """
    The figures of `data`, valued at `close`. `fetched_on` is the exchange's
    date of the fetch (splits after it apply to the number of shares), and
    `rates` the candles of each pair of `rate_pairs`, absent or empty without
    data.

    """
    kind = _kind(data.industry)
    income_years = sorted(
        (
            s
            for s in data.income_years
            if s.revenue is not None or s.net_income is not None
        ),
        key=lambda s: s.ends,
    )
    cash_years = sorted(
        (
            s
            for s in data.cash_flow_years
            if s.operating is not None or s.free is not None
        ),
        key=lambda s: s.ends,
    )
    last_income = income_years[-1] if income_years else None
    last_cash = cash_years[-1] if cash_years else None

    income, income_period = _income_period(data.income_ttm, last_income)
    cash, cash_period = _cash_period(data.cash_flow_ttm, last_cash)
    sheet = _balance_sheet(data)
    market = _market_value(data, fetched_on, close, listing_currency, splits, rates)

    revenue = _amount(income.revenue if income else None)
    operating = _amount(income.operating_income if income else None)
    net = _amount(income.net_income if income else None)
    ebitda = _amount(income.ebitda if income else None)
    free = _amount(cash.free if cash else None)
    equity = _amount(sheet.equity if sheet else None)
    total_debt = _amount(data.total_debt)
    held_cash = _amount(data.cash)
    net_debt = _sum(total_debt, held_cash, sign=-1)
    market_value = market.value
    enterprise = _sum(market_value, net_debt)

    blocks: dict[str, dict[str, _Value]] = {
        "current": _period_figures(revenue, operating, net, free),
        "profitability": {
            "gross_margin": _over(
                _amount(income.gross_profit if income else None), revenue, NO_REVENUE
            ),
            "operating_margin": _over(operating, revenue, NO_REVENUE),
            "net_margin": _over(net, revenue, NO_REVENUE),
            "return_on_equity": _over(net, equity, NO_EQUITY),
        },
        "growth": _growth(income_years),
        "debt": {
            "total_debt": total_debt,
            "cash": held_cash,
            "net_debt": net_debt,
            "net_debt_to_ebitda": _over(net_debt, ebitda, NO_EBITDA),
            "debt_to_equity": _over(total_debt, equity, NO_EQUITY),
            "current_ratio": _over(
                _amount(sheet.current_assets if sheet else None),
                _amount(sheet.current_liabilities if sheet else None),
                NO_LIABILITIES,
            ),
            "interest_cover": _over(
                _amount(last_income.ebit if last_income else None),
                _amount(last_income.interest_expense if last_income else None),
                NO_INTEREST,
            ),
        },
        "valuation": {
            "market_value": market_value,
            "enterprise_value": enterprise,
            "pe": _over(market_value, net, A_LOSS),
            "pb": _over(market_value, equity, NO_EQUITY),
            "ev_to_ebitda": _over(enterprise, ebitda, NO_EBITDA),
            "fcf_yield": _over(free, market_value, NOT_REPORTED),
        },
    }
    years = _years(income_years, cash_years)
    if kind != "other":
        for name, fields in _NOT_FOR_BANKS.items():
            rows = [row for _, row in years] if name == "years" else [blocks[name]]
            for row in rows:
                row.update(dict.fromkeys(fields, _Value(None, BANK_OR_INSURER)))

    # The signs read the blocks, so they never contradict a figure shown, and
    # what doesn't apply to a bank or insurer is already null there.
    run = _consecutive_years(income_years)
    signs = _signs(kind, data, run, cash_years, blocks, sheet, ebitda)

    return FundamentalFigures(
        kind=kind,
        years=[
            YearFigures.model_validate({"ends": ends} | _amounts(row))
            for ends, row in years
        ],
        current=CurrentFigures.model_validate(_amounts(blocks["current"])),
        profitability=Profitability.model_validate(_amounts(blocks["profitability"])),
        growth=Growth.model_validate(_amounts(blocks["growth"])),
        debt=Debt.model_validate(_amounts(blocks["debt"])),
        valuation=Valuation.model_validate(_amounts(blocks["valuation"])),
        income=income_period,
        cash_flow=cash_period,
        balance_sheet=sheet.ends if sheet else None,
        rate_session=market.session,
        rate_warning=market.warning,
        missing=_missing_years(years)
        + [
            MissingFigure(field=f"{name}.{field}", reason=value.reason)
            for name, block in blocks.items()
            for field, value in block.items()
            if value.reason is not None
        ],
        signs=signs,
        note=_note(data),
    )


def _kind(industry: str | None) -> Kind:
    if industry is None or industry == "insurance-brokers":
        return "other"
    if industry.startswith("banks-"):
        return "bank"
    return "insurer" if industry.startswith("insurance-") else "other"


def _amount(value: float | None) -> _Value:
    """A statement's amount in whole units."""
    return _Value(None, NOT_REPORTED) if value is None else _Value(round(value))


def _amounts(block: Mapping[str, _Value]) -> dict[str, float | None]:
    return {field: value.amount for field, value in block.items()}


def _sum(first: _Value, second: _Value, sign: int = 1) -> _Value:
    """`first` plus `sign` times `second`, null with the first missing reason."""
    if first.amount is None:
        return first
    if second.amount is None:
        return second
    return _Value(first.amount + sign * second.amount)


def _over(top: _Value, bottom: _Value, not_positive: str) -> _Value:
    """
    `top` over `bottom` to 4 decimals; null with the first missing part's
    reason, or `not_positive`.

    """
    if top.amount is None:
        return top
    if bottom.amount is None:
        return bottom
    if bottom.amount <= 0:
        return _Value(None, not_positive)
    return _Value(round(top.amount / bottom.amount, RATIO_DECIMALS))


def _period_figures(
    revenue: _Value, operating: _Value, net: _Value, free: _Value
) -> dict[str, _Value]:
    return {
        "revenue": revenue,
        "operating_income": operating,
        "net_income": net,
        "free_cash_flow": free,
        "operating_margin": _over(operating, revenue, NO_REVENUE),
        "net_margin": _over(net, revenue, NO_REVENUE),
    }


def _years(
    income_years: Sequence[IncomeStatement], cash_years: Sequence[CashFlowStatement]
) -> list[tuple[date, dict[str, _Value]]]:
    income = {s.ends: s for s in income_years}
    cash = {s.ends: s for s in cash_years}
    rows: list[tuple[date, dict[str, _Value]]] = []
    for ends in sorted(income.keys() | cash.keys())[-MAX_YEARS:]:
        statement, flow = income.get(ends), cash.get(ends)
        rows.append(
            (
                ends,
                _period_figures(
                    _amount(statement.revenue if statement else None),
                    _amount(statement.operating_income if statement else None),
                    _amount(statement.net_income if statement else None),
                    _amount(flow.free if flow else None),
                ),
            )
        )
    return rows


def _missing_years(
    years: Sequence[tuple[date, Mapping[str, _Value]]],
) -> list[MissingFigure]:
    # One entry per field and reason, naming the years unless it's all of them.
    found: dict[tuple[str, str], list[int]] = {}
    for ends, row in years:
        for field, value in row.items():
            if value.reason is not None:
                found.setdefault((field, value.reason), []).append(ends.year)
    return [
        MissingFigure(
            field=f"years.{field}",
            reason=reason
            if len(named) == len(years)
            else f"{reason} ({', '.join(map(str, named))})",
        )
        for (field, reason), named in found.items()
    ]


def _income_period(
    ttm: IncomeStatement | None, last: IncomeStatement | None
) -> tuple[IncomeStatement | None, StatementPeriod]:
    if (
        ttm is not None
        and ttm.net_income is not None
        and (last is None or ttm.ends >= last.ends)
    ):
        return ttm, StatementPeriod(basis="ttm", ends=ttm.ends)
    return last, _fiscal_year(last.ends if last else None)


def _cash_period(
    ttm: CashFlowStatement | None, last: CashFlowStatement | None
) -> tuple[CashFlowStatement | None, StatementPeriod]:
    if (
        ttm is not None
        and ttm.free is not None
        and (last is None or ttm.ends >= last.ends)
    ):
        return ttm, StatementPeriod(basis="ttm", ends=ttm.ends)
    return last, _fiscal_year(last.ends if last else None)


def _fiscal_year(ends: date | None) -> StatementPeriod:
    return StatementPeriod(basis=None if ends is None else "fiscal_year", ends=ends)


def _growth(years: Sequence[IncomeStatement]) -> dict[str, _Value]:
    run = _consecutive_years(years)

    def growth(n: int, line: str, not_positive: str) -> _Value:
        if len(run) <= n:
            return _Value(None, TOO_FEW_YEARS)
        last = _amount(getattr(run[0], line))
        first = _amount(getattr(run[n], line))
        if last.amount is None:
            return last
        if first.amount is None:
            return first
        if first.amount <= 0 or (n > 1 and last.amount < 0):
            return _Value(None, not_positive)
        ratio = float((last.amount / first.amount) ** (1 / n))
        return _Value(round(ratio - 1, RATIO_DECIMALS))

    return {
        f"{line}_{n}y": growth(n, line, not_positive)
        for line, not_positive in (("revenue", NO_REVENUE), ("net_income", A_LOSS))
        for n in (1, 3)
    }


def _consecutive_years(years: Sequence[IncomeStatement]) -> list[IncomeStatement]:
    """
    The unbroken run of fiscal years up to the last, newest first: a missing
    year ends it, so neither growth nor a fall spans a gap.

    """
    run: list[IncomeStatement] = []
    for year in reversed(years):
        if run and round((run[-1].ends - year.ends).days / 365.25) != 1:
            break
        run.append(year)
    return run[:MAX_YEARS]


def _falls(run: Sequence[IncomeStatement], line: str) -> list[int]:
    """
    The amounts of `line` over the years it fell in a row up to the last,
    oldest first: one more than the number of falls.

    """
    amounts: list[int] = []
    for year in run:
        value: float | None = getattr(year, line)
        if value is None or (amounts and round(value) <= amounts[-1]):
            break
        amounts.append(round(value))
    return amounts[::-1]


def _money(amount: float) -> str:
    if abs(amount) >= 1e9:
        return f"{amount / 1e9:,.1f}bn"
    if abs(amount) >= 1e6:
        return f"{amount / 1e6:,.1f}m"
    return f"{amount:,.0f}"


def _in(amount: float, currency: str | None) -> str:
    return _money(amount) if currency is None else f"{_money(amount)} {currency}"


def _signs(
    kind: Kind,
    data: Fundamentals,
    run: Sequence[IncomeStatement],
    cash_years: Sequence[CashFlowStatement],
    blocks: Mapping[str, Mapping[str, _Value]],
    sheet: BalanceSheet | None,
    ebitda: _Value,
) -> list[WarningSign]:
    currency = data.currency
    signs: list[WarningSign] = []

    def add(sign: SignName, detail: str) -> None:
        signs.append(WarningSign(sign=sign, detail=detail))

    fallen: list[str] = []
    falling: tuple[tuple[SignName, str, str], ...] = (
        ("falling_profit", "net_income", "net income"),
        ("falling_revenue", "revenue", "revenue"),
    )
    for sign, line, name in falling:
        if sign == "falling_revenue" and kind != "other":
            continue
        amounts = _falls(run, line)
        if len(amounts) > FALLING_YEARS:
            fallen.append(name)
            add(
                sign,
                f"{name.capitalize()} fell in each of the last {len(amounts) - 1} "
                f"fiscal years, from {_money(amounts[0])} to "
                f"{_in(amounts[-1], currency)}.",
            )

    pe = blocks["valuation"]["pe"].amount
    if fallen and pe is not None and pe < LOW_PE:
        add(
            "cheap_on_falling_business",
            f"P/E of {pe}, below {LOW_PE}, while {' and '.join(fallen)} fell.",
        )

    net = blocks["current"]["net_income"].amount
    if net is not None and net < 0:
        add("loss", f"Net income of {_in(net, currency)}.")
    free = blocks["current"]["free_cash_flow"].amount
    if free is not None and free < 0:
        add("negative_free_cash_flow", f"Free cash flow of {_in(free, currency)}.")

    if kind == "other":
        operating = {s.ends: s.operating for s in cash_years}
        both = [
            (round(flow), round(year.net_income))
            for year in run[:CASH_YEARS]
            if (flow := operating.get(year.ends)) is not None
            and year.net_income is not None
        ]
        if len(both) == CASH_YEARS:
            flow = sum(pair[0] for pair in both)
            profit = sum(pair[1] for pair in both)
            if profit > 0 and flow < profit:
                add(
                    "profit_without_cash",
                    f"Over the last {CASH_YEARS} fiscal years, operating cash flow "
                    f"of {_money(flow)} against net income of "
                    f"{_in(profit, currency)}.",
                )

    _debt_signs(data, blocks, ebitda, add)

    equity = sheet.equity if sheet else None
    if equity is not None and round(equity) <= 0:
        add("negative_equity", f"Equity of {_in(round(equity), currency)}.")
    return signs


def _debt_signs(
    data: Fundamentals,
    blocks: Mapping[str, Mapping[str, _Value]],
    ebitda: _Value,
    add: Callable[[SignName, str], None],
) -> None:
    net_debt = blocks["debt"]["net_debt"].amount
    ratio = blocks["debt"]["net_debt_to_ebitda"]
    # A net debt above 0 only: net cash is never high debt. EBITDA of 0 or less
    # leaves no ratio, and any net debt is above 4 times it.
    if net_debt is not None and net_debt > 0:
        above = ratio.amount is not None and ratio.amount > HIGH_DEBT
        if ebitda.amount is not None and (above or ratio.reason == NO_EBITDA):
            judged = f"above {HIGH_DEBT} times" if above else "which isn't positive"
            usual = (
                " High debt is usual in this sector."
                if data.sector in _HIGH_DEBT_SECTORS
                else ""
            )
            add(
                "high_debt",
                f"Net debt of {_money(net_debt)} against EBITDA of "
                f"{_in(ebitda.amount, data.currency)}, {judged}.{usual}",
            )

    cover = blocks["debt"]["interest_cover"].amount
    if cover is not None and cover < THIN_INTEREST_COVER:
        add(
            "thin_interest_cover",
            f"EBIT covers interest {cover} times, below {THIN_INTEREST_COVER}.",
        )


def _note(data: Fundamentals) -> str | None:
    notes: list[str] = []
    sheets = [s for s in data.yearly_balance_sheets if s.total_debt is not None]
    if data.total_debt is not None and sheets:
        newest = max(sheets, key=lambda s: s.ends)
        summary, listed = round(data.total_debt), round(newest.total_debt or 0)
        if summary > listed * DEBT_MISMATCH or summary * DEBT_MISMATCH < listed:
            notes.append(
                f"Yahoo's summary gives a debt of {_in(summary, data.currency)}, "
                f"the balance sheet of {newest.ends.isoformat()} {_money(listed)}: "
                "treat the debt figures with care."
            )
    if data.sector == "real_estate":
        notes.append(
            "For a property company, revaluations can distort net income and P/E."
        )
    return " ".join(notes) or None


def _balance_sheet(data: Fundamentals) -> BalanceSheet | None:
    """The newest sheet with an equity; on the same date, the yearly one."""
    sheets = [(s, False) for s in data.quarterly_balance_sheets] + [
        (s, True) for s in data.yearly_balance_sheets
    ]
    with_equity = [pair for pair in sheets if pair[0].equity is not None]
    if not with_equity:
        return None
    return max(with_equity, key=lambda pair: (pair[0].ends, pair[1]))[0]


def _market_value(
    data: Fundamentals,
    fetched_on: date,
    close: Candle,
    listing_currency: str,
    splits: Sequence[Split],
    rates: Mapping[str, Sequence[Candle]],
) -> _Rates:
    shares = listed_shares(data)
    if shares is None:
        return _Rates(_Value(None, NOT_REPORTED), None, None)
    if data.currency is None:
        return _Rates(_Value(None, UNKNOWN_CURRENCY), None, None)
    value = shares * split_factor(splits, fetched_on) * close.close

    used: list[date] = []
    warnings: list[str] = []
    # Out of the listing's currency into euros, then into the reporting one;
    # a currency that is the euro needs no rate.
    for currency, power in ((listing_currency, -1), (data.currency, 1)):
        pair = None if data.currency == listing_currency else fx_pair(currency)
        if pair is None:
            continue
        candles = rates.get(pair, ())
        usable = [c for c in candles if c.date <= close.date and c.close > 0]
        if not usable:
            reason = f"no exchange rate from {listing_currency} to {data.currency}"
            return _Rates(_Value(None, reason), None, None)
        newest = max(usable, key=lambda c: c.date)
        value *= round(newest.close, RATE_DECIMALS) ** power
        used.append(newest.date)
        if max(c.date for c in candles) < close.date:
            warnings.append(
                f"The EUR/{currency} rate for {close.date.isoformat()} isn't "
                f"available yet; {newest.date.isoformat()}'s is used."
            )
    return _Rates(
        _Value(round(value)), min(used, default=None), " ".join(warnings) or None
    )
