"""
The growth in free cash flow that a share price assumes, and the value per share
at a growth the caller gives: two readings of one model, held against what the
company achieved.

The cash flow grows at one yearly rate for `GROWTH_YEARS` years, then moves in
equal steps over `FADE_YEARS` years to the long-term growth, which it keeps for
ever. The assumed growth is the rate at which the discounted cash flows are worth
the market value. Yahoo's free cash flow is after interest, so it's set against
the market value without net debt: adding the debt would count the interest
twice.

Pure functions over the figures of `fartt.fundamentals`, no I/O.

"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from functools import partial
from itertools import pairwise
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

from fartt.fundamentals import (
    BANK_OR_INSURER,
    NOT_REPORTED,
    FundamentalFigures,
    MissingFigure,
    YearFigures,
)

# The same for every company and currency: a rate per company would need inputs
# that are themselves guesses.
DISCOUNT_RATE = 0.09
LONG_TERM_GROWTH = 0.025

DISCOUNT_RATES = (0.05, 0.20)  # What's accepted, both ends included
LONG_TERM_GROWTHS = (0.0, 0.04)
GROWTHS = (-0.50, 1.00)  # Also where the assumed growth is looked for
MIN_SPREAD = 0.02  # The long-term growth stays this far below the discount rate

GROWTH_YEARS = 5
FADE_YEARS = 5
AVERAGE_YEARS = 3
RATE_STEP = 0.01  # Each start is also worked out this far below and above

GROWTH_DECIMALS = 4
VALUE_DECIMALS = 2
_RATE_DECIMALS = 6  # Keeps 0.09 - 0.01 at 0.08
_HALVINGS = 50

NO_CASH = "not meaningful: free cash flow is zero or negative"
NOT_CONSECUTIVE = "fewer than three consecutive fiscal years"
NO_MARKET_VALUE = "not meaningful: the market value is zero"
ABOVE = "the price assumes growth above 100% a year"
BELOW = "the price assumes growth below -50% a year"

StartName = Literal["latest", "average_3y"]
StartBasis = Literal["ttm", "fiscal_year", "three_fiscal_years"]


class AssumptionRefused(ValueError):
    """An assumption outside what's accepted; the message names the range."""


class Assumptions(BaseModel):
    discount_rate: float = Field(description="The yearly return an investor asks for")
    long_term_growth: float = Field(description="Yearly growth after year 10")
    growth: float | None = Field(
        description="The growth value_per_share is worked out at, when given"
    )
    growth_years: int = Field(default=GROWTH_YEARS, description="Years at one growth")
    fade_years: int = Field(
        default=FADE_YEARS, description="Years moving to the long-term growth"
    )


class StartPeriod(BaseModel):
    basis: StartBasis
    ends: date = Field(description="Where the period ends")


class _Start(BaseModel):
    cash_flow: int = Field(description="The starting free cash flow")
    period: StartPeriod


class GrowthAtRate(BaseModel):
    discount_rate: float
    growth: float | None = Field(description="The yearly growth the price assumes")


class GrowthStart(_Start):
    rates: list[GrowthAtRate]


class GrowthStarts(BaseModel):
    latest: GrowthStart | None
    average_3y: GrowthStart | None


class AssumedGrowth(BaseModel):
    low: float | None = Field(description="The lowest result; null without any")
    high: float | None = Field(description="The highest result; null without any")
    starts: GrowthStarts


class ValueAtRate(BaseModel):
    discount_rate: float
    value: float = Field(description="Per share, in the listing currency")


class ValueStart(_Start):
    rates: list[ValueAtRate]


class ValueStarts(BaseModel):
    latest: ValueStart | None
    average_3y: ValueStart | None


class ValuePerShare(BaseModel):
    low: float | None = Field(description="The lowest result; null without any")
    high: float | None = Field(description="The highest result; null without any")
    starts: ValueStarts


class AchievedGrowth(BaseModel):
    revenue_1y: float | None
    revenue_3y: float | None


@dataclass(frozen=True)
class ValueEstimate:
    assumed_growth: AssumedGrowth | None
    achieved: AchievedGrowth
    value_per_share: ValuePerShare | None
    missing: list[MissingFigure]


class _Found(NamedTuple):
    cash_flow: int
    period: StartPeriod


def check_assumptions(
    discount_rate: float, long_term_growth: float, growth: float | None
) -> Assumptions:
    """The assumptions as given, or `AssumptionRefused` naming what's accepted."""
    low, high = DISCOUNT_RATES
    if not low <= discount_rate <= high:
        raise AssumptionRefused(
            f"discount_rate must be from {low} to {high}, not {discount_rate}."
        )
    low, high = LONG_TERM_GROWTHS
    spread = round(discount_rate - long_term_growth, _RATE_DECIMALS)
    if not low <= long_term_growth <= high or spread < MIN_SPREAD:
        raise AssumptionRefused(
            f"long_term_growth must be from {low} to {high} and at least "
            f"{MIN_SPREAD} below the discount_rate ({discount_rate}), not "
            f"{long_term_growth}."
        )
    low, high = GROWTHS
    if growth is not None and not low <= growth <= high:
        raise AssumptionRefused(f"growth must be from {low} to {high}, not {growth}.")
    return Assumptions(
        discount_rate=discount_rate,
        long_term_growth=long_term_growth,
        growth=growth,
    )


def modelled_value(
    cash_flow: float, growth: float, discount_rate: float, long_term_growth: float
) -> float:
    value = 0.0
    for year in range(1, GROWTH_YEARS + FADE_YEARS + 1):
        faded = max(0, year - GROWTH_YEARS) / FADE_YEARS
        cash_flow *= 1 + growth + (long_term_growth - growth) * faded
        value += cash_flow / (1 + discount_rate) ** year
    after = cash_flow * (1 + long_term_growth) / (discount_rate - long_term_growth)
    return value + after / (1 + discount_rate) ** (GROWTH_YEARS + FADE_YEARS)


def _assumed(value_at: Callable[[float], float], market_value: float) -> float | str:
    low, high = GROWTHS
    if value_at(high) < market_value:
        return ABOVE
    if value_at(low) > market_value:
        return BELOW
    for _ in range(_HALVINGS):
        middle = (low + high) / 2
        if value_at(middle) < market_value:
            low = middle
        else:
            high = middle
    return round((low + high) / 2, GROWTH_DECIMALS)


def calculate_value_estimate(
    figures: FundamentalFigures, close: float, assumptions: Assumptions
) -> ValueEstimate:
    """
    The growth the market value of `figures` assumes and, with a growth in
    `assumptions`, the value per share at it, in the currency of `close`.

    """
    known = {m.field: m.reason for m in figures.missing}
    achieved = AchievedGrowth(
        revenue_1y=figures.growth.revenue_1y, revenue_3y=figures.growth.revenue_3y
    )
    market_value = figures.valuation.market_value
    missing = [
        MissingFigure(field=field, reason=known[source])
        for field, value, source in (
            ("market_value", market_value, "valuation.market_value"),
            ("achieved.revenue_1y", achieved.revenue_1y, "growth.revenue_1y"),
            ("achieved.revenue_3y", achieved.revenue_3y, "growth.revenue_3y"),
        )
        if value is None
    ]
    wanted = assumptions.growth

    refusal = None
    if figures.kind != "other":
        refusal = BANK_OR_INSURER
    elif market_value is None:
        refusal = known["valuation.market_value"]
    elif market_value <= 0:
        refusal = NO_MARKET_VALUE
    if refusal is not None or market_value is None:
        reason = refusal or NOT_REPORTED
        missing.append(MissingFigure(field="assumed_growth", reason=reason))
        if wanted is not None:
            missing.append(MissingFigure(field="value_per_share", reason=reason))
        return ValueEstimate(None, achieved, None, missing)

    found: dict[StartName, _Found] = {}
    candidates: tuple[tuple[StartName, _Found | str], ...] = (
        ("latest", _latest(figures)),
        ("average_3y", _average(figures.years)),
    )
    for name, start in candidates:
        if isinstance(start, _Found):
            found[name] = start
            continue
        blocks = ["assumed_growth"]
        if wanted is not None:
            blocks.append("value_per_share")
        missing += [
            MissingFigure(field=f"{block}.starts.{name}", reason=start)
            for block in blocks
        ]

    rates = [
        round(assumptions.discount_rate + step, _RATE_DECIMALS)
        for step in (-RATE_STEP, 0, RATE_STEP)
    ]
    assumed = _assumed_growth(found, rates, assumptions, market_value, missing)
    per_share = (
        None
        if wanted is None
        else _value_per_share(
            found, rates, assumptions.long_term_growth, wanted, close / market_value
        )
    )
    return ValueEstimate(assumed, achieved, per_share, missing)


def _latest(figures: FundamentalFigures) -> _Found | str:
    """The current free cash flow, or why it can't start an estimate."""
    amount = figures.current.free_cash_flow
    basis, ends = figures.cash_flow.basis, figures.cash_flow.ends
    if amount is None or basis is None or ends is None:
        return NOT_REPORTED
    return _start(amount, StartPeriod(basis=basis, ends=ends))


def _average(years: list[YearFigures]) -> _Found | str:
    """The mean of the last fiscal years, which must follow each other."""
    last = years[-AVERAGE_YEARS:]
    if len(last) < AVERAGE_YEARS or any(
        round((after.ends - before.ends).days / 365.25) != 1
        for before, after in pairwise(last)
    ):
        return NOT_CONSECUTIVE
    amounts = [y.free_cash_flow for y in last if y.free_cash_flow is not None]
    if len(amounts) < AVERAGE_YEARS:
        without = ", ".join(str(y.ends.year) for y in last if y.free_cash_flow is None)
        return f"{NOT_REPORTED} ({without})"
    return _start(
        round(sum(amounts) / AVERAGE_YEARS),
        StartPeriod(basis="three_fiscal_years", ends=last[-1].ends),
    )


def _start(cash_flow: int, period: StartPeriod) -> _Found | str:
    return NO_CASH if cash_flow <= 0 else _Found(cash_flow, period)


def _assumed_growth(
    found: dict[StartName, _Found],
    discount_rates: list[float],
    assumptions: Assumptions,
    market_value: float,
    missing: list[MissingFigure],
) -> AssumedGrowth:
    """Each start's growth per discount rate; `missing` gets those out of reach."""
    starts: dict[StartName, GrowthStart] = {}
    for name, (cash_flow, period) in found.items():
        rates: list[GrowthAtRate] = []
        out_of_reach: dict[str, list[float]] = {}
        for discount_rate in discount_rates:
            growth = _assumed(
                partial(
                    modelled_value,
                    cash_flow,
                    discount_rate=discount_rate,
                    long_term_growth=assumptions.long_term_growth,
                ),
                market_value,
            )
            if isinstance(growth, str):
                out_of_reach.setdefault(growth, []).append(discount_rate)
                growth = None
            rates.append(GrowthAtRate(discount_rate=discount_rate, growth=growth))
        missing += [
            MissingFigure(
                field=f"assumed_growth.starts.{name}.rates",
                reason=f"{reason} (at a discount rate of {', '.join(map(str, at))})",
            )
            for reason, at in out_of_reach.items()
        ]
        starts[name] = GrowthStart(cash_flow=cash_flow, period=period, rates=rates)
    results = [
        r.growth for s in starts.values() for r in s.rates if r.growth is not None
    ]
    return AssumedGrowth(
        low=min(results, default=None),
        high=max(results, default=None),
        starts=GrowthStarts(
            latest=starts.get("latest"), average_3y=starts.get("average_3y")
        ),
    )


def _value_per_share(
    found: dict[StartName, _Found],
    discount_rates: list[float],
    long_term_growth: float,
    growth: float,
    price_per_value: float,
) -> ValuePerShare:
    """The modelled value over the market value, times the close."""
    starts = {
        name: ValueStart(
            cash_flow=cash_flow,
            period=period,
            rates=[
                ValueAtRate(
                    discount_rate=rate,
                    value=round(
                        modelled_value(cash_flow, growth, rate, long_term_growth)
                        * price_per_value,
                        VALUE_DECIMALS,
                    ),
                )
                for rate in discount_rates
            ],
        )
        for name, (cash_flow, period) in found.items()
    }
    results = [r.value for s in starts.values() for r in s.rates]
    return ValuePerShare(
        low=min(results, default=None),
        high=max(results, default=None),
        starts=ValueStarts(
            latest=starts.get("latest"), average_3y=starts.get("average_3y")
        ),
    )
