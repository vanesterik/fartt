"""
Sector strength: how the funds of a market's eleven sectors did against the
market's index over 6 and 3 months, ranked by the 6 months, with a stock's own
strength beside its sector's. The ranking is context: a sector's rank doesn't
forecast returns.

A return is the close at the period's end plus the dividends going ex after
its start, up to and including its end, over the close at its start, minus 1,
as `score_call` adds dividends. A strength is that return less the index's
over the same dates.

Every figure in one answer covers the same dates. The window ends on the
oldest last session among the index, the ranked funds and the stock, counted on
the index's exchange; a fund or stock more than `MAX_SESSIONS_BACK` sessions
behind the index gets no figures instead. A ticker whose own exchange has had
no session since its last candle isn't behind. A missing close (or one of 0)
is replaced by the last one before it, up to `MAX_SESSIONS_BACK` sessions
back, and dividends then count from the close actually used. Pure functions,
no I/O.

"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

from fartt.data import (
    SECTORS,
    Candle,
    Dividend,
    Sector,
    session_before,
    session_on_or_before,
    sessions_in_range,
)
from fartt.scoring import RATE_DECIMALS, RATE_LOOKBACK_DAYS, Unscorable, rate_on

PeriodName = Literal["6m", "3m"]
# Sessions of the index's exchange; the rank is by the first.
PERIODS: dict[PeriodName, int] = {"6m": 126, "3m": 63}
# How far behind the index a fund or stock may be, and how far back a missing
# close is looked for.
MAX_SESSIONS_BACK = 5
STRENGTH_DECIMALS = 4


class Series(NamedTuple):
    ticker: str
    name: str
    currency: str
    exchange: str
    candles: Sequence[Candle]  # oldest first
    dividends: Sequence[Dividend]


class IndexReturn(BaseModel):
    ticker: str = Field(description="The market's index")
    name: str = Field(description="The index's name")
    currency: str = Field(description="The currency the sectors are compared in")
    return_6m: float = Field(description="Its return over 6 months, dividends in")
    return_3m: float | None = Field(
        description="Its return over 3 months, dividends in"
    )


class Period(BaseModel):
    sessions: int = Field(description="Sessions of the index's exchange")
    start: str = Field(description="The session the returns are measured from")
    end: str = Field(description="The session the returns are measured to")


class StockStrength(BaseModel):
    sector: Sector | None = Field(description="The stock's sector, by Yahoo")
    rank: int | None = Field(description="Its sector's rank, 1 the strongest")
    ranked: int = Field(description="How many sectors have a rank")
    strength_6m: float | None = Field(
        description="The stock's return less the index's over 6 months"
    )
    strength_3m: float | None = Field(
        description="The stock's return less the index's over 3 months"
    )
    sector_strength_6m: float | None = Field(
        description="Its sector's strength over 6 months"
    )
    sector_strength_3m: float | None = Field(
        description="Its sector's strength over 3 months"
    )


class SectorRow(BaseModel):
    rank: int | None = Field(description="By 6-month strength, 1 the strongest")
    sector: Sector = Field(description="The sector")
    ticker: str = Field(description="The fund that stands for it")
    strength_6m: float | None = Field(
        description="The fund's return less the index's over 6 months"
    )
    strength_3m: float | None = Field(
        description="The fund's return less the index's over 3 months"
    )
    note: str | None = Field(
        default=None, description="Why it has no rank or a figure is null"
    )


@dataclass(frozen=True)
class SectorStrength:  # not a NamedTuple: `index` is a tuple method
    index: IndexReturn
    periods: dict[PeriodName, Period]
    stock: StockStrength
    sectors: list[SectorRow]
    is_current: bool
    # Tickers whose last session is the window's end; empty when current.
    held_back_by: list[str]
    note: str | None


class NoIndexReturn(ValueError):
    """
    The index has no return over 6 months, so there's nothing to measure
    against.

    """


def calculate_sector_strength(
    index: Series,
    funds: Mapping[Sector, tuple[str, Series | str]],
    stock: Series,
    sector: Sector | None,
    rates: Sequence[Candle] | None,
    newest: date,
) -> SectorStrength:
    """
    Rank the sectors against `index` and put `stock` beside its `sector`.
    `funds` gives each sector's fund: its ticker and its data, or why there's
    none. `rates` are the EUR rates of the stock's currency, `None` when it
    isn't converted, and `newest` the newest closed session of the index's
    exchange. Raises `NoIndexReturn`.

    """
    exchange = index.exchange
    index = _with_closes(index)
    stock = _with_closes(stock)
    if not index.candles:
        raise NoIndexReturn(f"{index.ticker} has no closes.")
    index_reach = _reach(index, exchange, newest)

    reasons: dict[Sector, str] = {}
    ranked: dict[Sector, Series] = {}
    reach: dict[Sector, date] = {}
    for name in SECTORS:
        ticker, data = funds[name]
        if isinstance(data, str):
            reasons[name] = data
            continue
        data = _with_closes(data)
        if not data.candles:
            reasons[name] = f"{ticker} has no closes."
        elif data.currency != index.currency:
            reasons[name] = (
                f"{ticker} is in {data.currency}, the index in {index.currency}."
            )
        else:
            reached = _reach(data, exchange, newest)
            if _is_behind(exchange, reached, index_reach):
                reasons[name] = _behind_note(ticker)
            else:
                ranked[name] = data
                reach[name] = reached

    notes: list[str] = []
    stock_reach = None
    if stock.candles:
        stock_reach = _reach(stock, exchange, newest)
        if _is_behind(exchange, stock_reach, index_reach):
            stock_reach = None
            notes.append(f"{_behind_note(stock.ticker)[:-1]}, so it has no returns.")
    else:
        notes.append(f"{stock.ticker} has no closes, so it has no returns.")

    # The window ends where the oldest of the counted series reaches, and which
    # funds count depends on the window, so settle both together.
    while True:
        ends = [index_reach, *reach.values()]
        if stock_reach is not None:
            ends.append(stock_reach)
        end = min(ends)
        starts: dict[PeriodName, date] = {
            period: session_before(exchange, end, sessions)
            for period, sessions in PERIODS.items()
        }
        short: list[Sector] = [
            name
            for name, data in ranked.items()
            if _return(data, exchange, starts["6m"], end) is None
        ]
        if not short:
            break
        for name in short:
            reasons[name] = _short_note(ranked.pop(name), exchange, starts["6m"], end)
            del reach[name]

    index_returns: dict[PeriodName, float | None] = {
        period: _return(index, exchange, start, end) for period, start in starts.items()
    }
    index_6m = index_returns["6m"]
    if index_6m is None:
        raise NoIndexReturn(_short_note(index, exchange, starts["6m"], end))

    def strength(data: Series, period: PeriodName) -> float | None:
        own = _return(data, exchange, starts[period], end)
        against = index_returns[period]
        if own is None or against is None:
            return None
        return round(own - against, STRENGTH_DECIMALS)

    figures: dict[Sector, tuple[float, float | None]] = {}
    for name, data in ranked.items():
        six = strength(data, "6m")
        assert six is not None  # the loop dropped every fund without one
        three = strength(data, "3m")
        figures[name] = (six, three)
        if three is None:
            reasons[name] = f"{data.ticker} has no 3m return: a close is missing."
    order = sorted(figures, key=lambda name: -figures[name][0])  # stable
    rows = [
        SectorRow(
            rank=rank,
            sector=name,
            ticker=funds[name][0],
            strength_6m=figures[name][0],
            strength_3m=figures[name][1],
            note=reasons.get(name),
        )
        for rank, name in enumerate(order, start=1)
    ]
    rows += [
        SectorRow(
            rank=None,
            sector=name,
            ticker=funds[name][0],
            strength_6m=None,
            strength_3m=None,
            note=reasons[name],
        )
        for name in SECTORS
        if name not in figures
    ]

    own: dict[PeriodName, float | None] = {"6m": None, "3m": None}
    if stock_reach is not None:
        own, stock_notes = _stock_strengths(
            stock, index.currency, rates, exchange, starts, end, index_returns
        )
        notes += stock_notes

    rank = order.index(sector) + 1 if sector in figures else None
    if sector is not None and rank is None:
        notes.append(f"The stock's sector, {sector}, has no rank.")
    sector_6m, sector_3m = figures.get(sector, (None, None)) if sector else (None, None)

    held_back_by: list[str] = []
    if end < newest:
        counted = [(index.ticker, index_reach)]
        counted += [(ranked[name].ticker, reach[name]) for name in ranked]
        if stock_reach is not None:
            counted.append((stock.ticker, stock_reach))
        held_back_by = list(
            dict.fromkeys(ticker for ticker, reached in counted if reached == end)
        )

    return SectorStrength(
        index=IndexReturn(
            ticker=index.ticker,
            name=index.name,
            currency=index.currency,
            return_6m=round(index_6m, STRENGTH_DECIMALS),
            return_3m=_rounded(index_returns["3m"]),
        ),
        periods={
            period: Period(
                sessions=PERIODS[period],
                start=start.isoformat(),
                end=end.isoformat(),
            )
            for period, start in starts.items()
        },
        stock=StockStrength(
            sector=sector,
            rank=rank,
            ranked=len(figures),
            strength_6m=own["6m"],
            strength_3m=own["3m"],
            sector_strength_6m=sector_6m,
            sector_strength_3m=sector_3m,
        ),
        sectors=rows,
        is_current=end == newest,
        held_back_by=held_back_by,
        note=" ".join(notes) or None,
    )


def _stock_strengths(
    stock: Series,
    currency: str,
    rates: Sequence[Candle] | None,
    exchange: str,
    starts: Mapping[PeriodName, date],
    end: date,
    index_returns: Mapping[PeriodName, float | None],
) -> tuple[dict[PeriodName, float | None], list[str]]:
    """The stock's strength over each period, and why any is null."""
    strengths: dict[PeriodName, float | None] = {"6m": None, "3m": None}
    notes: list[str] = []
    converted = stock.currency != currency
    if converted and rates is None:
        note = (
            f"{stock.ticker} is in {stock.currency} and the index in {currency}, "
            "so its returns aren't compared."
        )
        return strengths, [note]
    rates = [c for c in rates or [] if c.close > 0]
    missing: list[PeriodName] = []
    unconverted = False
    stand_in: date | None = None
    for period, start in starts.items():
        start_rate = end_rate = 1.0
        if converted:
            first = _rate(stock.currency, rates, start)
            last = _rate(stock.currency, rates, end)
            if last is None:
                # The day's rate closes at midnight UTC: the newest one stands
                # in until then.
                newest = max(rates, key=lambda c: c.date, default=None)
                if newest is not None and timedelta(0) < end - newest.date <= timedelta(
                    days=RATE_LOOKBACK_DAYS
                ):
                    last = round(newest.close, RATE_DECIMALS)
                    stand_in = newest.date
            if first is None or last is None:
                unconverted = True
                continue
            start_rate, end_rate = first, last
        own = _return(stock, exchange, start, end, start_rate, end_rate)
        if own is None:
            missing.append(period)
            continue
        against = index_returns[period]
        if against is not None:
            strengths[period] = round(own - against, STRENGTH_DECIMALS)
    if missing:
        notes.append(
            f"{stock.ticker} has no {' or '.join(missing)} return: its closes "
            "don't cover the period."
        )
    if unconverted:
        notes.append(
            f"There's no EUR/{stock.currency} rate for the window, so "
            f"{stock.ticker} has no returns."
        )
    elif stand_in is not None:
        notes.append(
            f"The end's EUR/{stock.currency} rate isn't in yet; "
            f"{stand_in.isoformat()}'s is used."
        )
    return strengths, notes


def _rate(currency: str, rates: Sequence[Candle], day: date) -> float | None:
    try:
        return rate_on(currency, rates, day)
    except Unscorable:
        return None


def _with_closes(series: Series) -> Series:
    # A close of 0 is a missing one, and never divided by.
    return series._replace(candles=[c for c in series.candles if c.close > 0])


def _reach(series: Series, exchange: str, newest: date) -> date:
    # A day its own exchange was closed isn't a session it lacks.
    last = series.candles[-1].date
    if not sessions_in_range(series.exchange, last + timedelta(days=1), newest):
        return newest
    return session_on_or_before(exchange, last)


def _is_behind(exchange: str, reached: date, index_reach: date) -> bool:
    lacking = sessions_in_range(exchange, reached + timedelta(days=1), index_reach)
    return len(lacking) > MAX_SESSIONS_BACK


def _close(candles: Sequence[Candle], exchange: str, day: date) -> Candle | None:
    """The last candle on or before `day`, no more than 5 sessions back."""
    earliest = session_before(exchange, day, MAX_SESSIONS_BACK)
    for candle in reversed(candles):
        if candle.date <= day:
            return candle if candle.date >= earliest else None
    return None


def _return(
    series: Series,
    exchange: str,
    start: date,
    end: date,
    start_rate: float = 1.0,
    end_rate: float = 1.0,
) -> float | None:
    """
    The return from `start` to `end`, dividends in, with the prices divided by
    each date's rate; `None` when a close is missing.

    """
    first = _close(series.candles, exchange, start)
    last = _close(series.candles, exchange, end)
    if first is None or last is None:
        return None
    paid = sum(d.amount for d in series.dividends if first.date < d.date <= last.date)
    return (last.close + paid) / end_rate / (first.close / start_rate) - 1


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, STRENGTH_DECIMALS)


def _behind_note(ticker: str) -> str:
    return f"{ticker} is more than {MAX_SESSIONS_BACK} sessions behind the index."


def _short_note(series: Series, exchange: str, start: date, end: date) -> str:
    """Why `series` has no return from `start` to `end`."""
    first = series.candles[0].date
    if first > start:
        return (
            f"{series.ticker}'s closes start on {first.isoformat()}, "
            "too late for 6 months."
        )
    day = start if _close(series.candles, exchange, start) is None else end
    return (
        f"{series.ticker} has no close on {day.isoformat()} or the "
        f"{MAX_SESSIONS_BACK} sessions before it."
    )
