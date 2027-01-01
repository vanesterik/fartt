"""
A stock's P/E, P/B and EV/EBITDA against its own past, as pure functions over
the cached statements, candles and exchange rates: each session's close times
the ordinary shares at the end of the last fiscal year known then, against that
year's figures.

The past is a description, not a backtest: Yahoo shows later corrections of a
year's figures as if they were known at the time, and when the figures were
published is assumed (`KNOWN_AFTER_DAYS`).

"""

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import median
from typing import NamedTuple

from pydantic import BaseModel, Field

from fartt.data import (
    BalanceSheet,
    Candle,
    Fundamentals,
    IncomeStatement,
    Split,
    fx_pair,
)
from fartt.fundamentals import (
    A_LOSS,
    BANK_OR_INSURER,
    NO_EBITDA,
    NO_EQUITY,
    NOT_REPORTED,
    RATIO_DECIMALS,
    UNKNOWN_CURRENCY,
    Kind,
    MissingFigure,
    listed_shares,
    rate_pairs,
    split_factor,
)
from fartt.scoring import RATE_DECIMALS, RATE_LOOKBACK_DAYS, Unscorable, rate_on

KNOWN_AFTER_DAYS = 90  # After a fiscal year's end, its figures are known
MIN_SESSIONS = 250  # A ratio needs about a year of them
MAX_SHARE_GAP = 1.25  # Between the balance sheet's shares and the listed ones

NO_PRICE = "no price"


class PastRatio(BaseModel):
    now: float | None = Field(
        description="The newest session's ratio on the last known fiscal year"
    )
    low: float = Field(description="The lowest over the period")
    median: float = Field(description="The median over the period")
    high: float = Field(description="The highest over the period")
    position: float | None = Field(
        description=(
            "The share of the earlier sessions with a lower ratio than now, null "
            "when now is"
        )
    )
    start: date = Field(description="The first session with the ratio")
    end: date = Field(description="The last session with the ratio")
    sessions: int = Field(description="How many sessions have it")
    left_out: int = Field(
        description="Sessions with a known fiscal year but without the ratio"
    )


class AgainstPast(BaseModel):
    pe: PastRatio | None
    pb: PastRatio | None
    ev_to_ebitda: PastRatio | None


@dataclass(frozen=True)
class ValuationHistory:
    against_past: AgainstPast | None
    last_year: date | None  # The fiscal year `now` is on
    missing: list[MissingFigure]
    warning: str | None


class _Year(NamedTuple):
    ends: date
    income: IncomeStatement | None
    sheet: BalanceSheet | None


class _Ratio(NamedTuple):
    amount: float | None
    reason: str | None = None  # Why there's no amount


class _Session(NamedTuple):
    day: date
    ratios: dict[str, _Ratio]


class _Converted(NamedTuple):
    factor: float  # From the listing's currency into the reporting one
    stand_ins: list[str]  # Sentences on older rates that were used


def calculate_valuation_history(
    data: Fundamentals,
    kind: Kind,
    fetched_on: date,
    candles: Sequence[Candle],  # Oldest first
    listing_currency: str,
    splits: Sequence[Split],
    rates: Mapping[
        str, Sequence[Candle]
    ],  # Each pair of rate_pairs, empty without data
) -> ValuationHistory:
    """
    The ratios of `data` over the sessions of `candles`. `fetched_on` is the
    exchange's date of the statements' fetch: splits after it apply to the
    number of shares.

    """
    usable = {
        pair: sorted((c for c in rates.get(pair, ()) if c.close > 0), key=_day)
        for pair in rate_pairs(data.currency, listing_currency)
    }
    reason = _no_past(data, listing_currency, usable)
    if reason is not None:
        missing = [MissingFigure(field="against_past", reason=reason)]
        return ValuationHistory(None, None, missing, None)

    years = _fiscal_years(data)
    known_from = [y.ends + timedelta(days=KNOWN_AFTER_DAYS) for y in years]
    factor = split_factor(splits, fetched_on)
    dates = {pair: [c.date for c in series] for pair, series in usable.items()}
    sessions: list[_Session] = []
    stand_ins: list[str] = []
    year: _Year | None = None
    for candle in candles:
        index = bisect_right(known_from, candle.date) - 1
        if index < 0:
            continue
        year = years[index]
        converted = _conversion(
            data.currency, listing_currency, usable, dates, candle.date
        )
        sessions.append(
            _Session(candle.date, _ratios(year, candle, factor, converted, data))
        )
        stand_ins = converted.stand_ins if isinstance(converted, _Converted) else []

    blocks: dict[str, PastRatio | None] = {}
    missing: list[MissingFigure] = []
    for name in AgainstPast.model_fields:
        if name == "ev_to_ebitda" and kind != "other":
            blocks[name] = None
            missing.append(
                MissingFigure(field=f"against_past.{name}", reason=BANK_OR_INSURER)
            )
            continue
        blocks[name], gap = _past_ratio(name, sessions)
        if gap is not None:
            missing.append(gap)
    return ValuationHistory(
        AgainstPast(**blocks),
        year.ends if year else None,
        missing,
        " ".join(stand_ins) or None,
    )


def _day(candle: Candle) -> date:
    return candle.date


def _no_past(
    data: Fundamentals, listing_currency: str, rates: Mapping[str, Sequence[Candle]]
) -> str | None:
    """Why there's no past at all, if there's none."""
    sheets = sorted(data.yearly_balance_sheets, key=lambda s: s.ends)
    sheet = sheets[-1] if sheets else None
    shares = sheet.ordinary_shares if sheet else None
    listed = listed_shares(data)
    if sheet is None or not shares or not listed:
        return (
            "the number of shares isn't known, so it can't be checked that one "
            "listed share is one ordinary share"
        )
    if max(shares, listed) > MAX_SHARE_GAP * min(shares, listed):
        return (
            f"one listed share isn't one ordinary share: the balance sheet of "
            f"{sheet.ends.isoformat()} has {shares:,.0f} ordinary shares, today's "
            f"market value stands for {listed:,.0f}"
        )
    if data.currency is None:
        return UNKNOWN_CURRENCY
    if not all(rates.values()):
        return f"no exchange rate from {listing_currency} to {data.currency}"
    return None


def _fiscal_years(data: Fundamentals) -> list[_Year]:
    income = {s.ends: s for s in data.income_years}
    sheets = {s.ends: s for s in data.yearly_balance_sheets}
    return [
        _Year(ends, income.get(ends), sheets.get(ends))
        for ends in sorted(income.keys() | sheets.keys())
    ]


def _conversion(
    reporting: str | None,
    listing: str,
    rates: Mapping[str, Sequence[Candle]],
    dates: Mapping[str, Sequence[date]],
    day: date,
) -> _Converted | str:
    """The day's factor into the reporting currency, or why there's none."""
    factor = 1.0
    stand_ins: list[str] = []
    # Out of the listing's currency into euros, then into the reporting one;
    # a currency that is the euro needs no rate.
    for currency, power in ((listing, -1), (reporting, 1)):
        pair = None if reporting == listing or currency is None else fx_pair(currency)
        if currency is None or pair is None:
            continue
        # rate_on walks its whole list, so it gets the days that count, and one
        # past the day to show the rates reach it.
        start = bisect_left(dates[pair], day - timedelta(days=RATE_LOOKBACK_DAYS))
        window = rates[pair][start : bisect_right(dates[pair], day) + 1]
        try:
            rate = rate_on(currency, window, day)
        except Unscorable:
            # The day's rate may not be published yet: an older one stands in.
            if not window or window[-1].date >= day:
                return f"no exchange rate from {listing} to {reporting} for {day}"
            rate = round(window[-1].close, RATE_DECIMALS)
            stand_ins.append(
                f"The EUR/{currency} rate for {day.isoformat()} isn't available "
                f"yet; {window[-1].date.isoformat()}'s is used."
            )
        factor *= rate**power
    return _Converted(factor, stand_ins)


def _ratios(
    year: _Year,
    candle: Candle,
    split: float,
    converted: _Converted | str,
    data: Fundamentals,
) -> dict[str, _Ratio]:
    sheet, income = year.sheet, year.income
    shares = sheet.ordinary_shares if sheet else None
    reason = (
        converted
        if isinstance(converted, str)
        else NO_PRICE
        if candle.close <= 0
        else NOT_REPORTED
        if not shares
        else None
    )
    if reason is not None or isinstance(converted, str) or not shares:
        return dict.fromkeys(AgainstPast.model_fields, _Ratio(None, reason))
    value = round(shares * split * candle.close * converted.factor)
    debt = sheet.total_debt if sheet else None
    cash = sheet.cash if sheet else None
    enterprise = (
        None if debt is None or cash is None else value + round(debt) - round(cash)
    )
    return {
        "pe": _ratio(value, income.net_income if income else None, A_LOSS),
        "pb": _ratio(value, sheet.equity if sheet else None, NO_EQUITY),
        "ev_to_ebitda": _ratio(
            enterprise, income.ebitda if income else None, NO_EBITDA
        ),
    }


def _ratio(top: float | None, bottom: float | None, not_positive: str) -> _Ratio:
    if top is None or bottom is None:
        return _Ratio(None, NOT_REPORTED)
    if round(bottom) <= 0:
        return _Ratio(None, not_positive)
    return _Ratio(round(top / round(bottom), RATIO_DECIMALS))


def _past_ratio(
    name: str, sessions: Sequence[_Session]
) -> tuple[PastRatio | None, MissingFigure | None]:
    """One ratio over the sessions, and what of it is missing."""
    have = [(s.day, x) for s in sessions if (x := s.ratios[name].amount) is not None]
    if len(have) < MIN_SESSIONS:
        reason = (
            f"only {len(have)} sessions have it; at least {MIN_SESSIONS} are needed"
        )
        return None, MissingFigure(field=f"against_past.{name}", reason=reason)
    newest = sessions[-1].ratios[name]
    now = newest.amount
    values = [x for _, x in have]
    position = None
    gap = None
    if now is None:
        gap = MissingFigure(
            field=f"against_past.{name}.now", reason=newest.reason or NOT_REPORTED
        )
    else:
        earlier = values[:-1]
        position = round(sum(x < now for x in earlier) / len(earlier), RATIO_DECIMALS)
    return (
        PastRatio(
            now=now,
            low=min(values),
            median=round(median(values), RATIO_DECIMALS),
            high=max(values),
            position=position,
            start=have[0][0],
            end=have[-1][0],
            sessions=len(have),
            left_out=len(sessions) - len(have),
        ),
        gap,
    )
