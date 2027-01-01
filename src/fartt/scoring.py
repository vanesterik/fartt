"""
Scoring a call: how the stock did against the benchmark over its horizon.

Every return is in EUR, the account's currency and IWDA.AS's: a price in
another currency is divided by that day's `EUR<CCY>=X` close (units of the
currency per euro). The stock's return runs from `decision_session`, or from
the next session when that had already opened at `recorded_at` (the agent may
have seen its price), to `horizon_ends`, with the dividends going ex after the
first and up to and including the second added at face value, converted at the
end's rate. The benchmark's runs from its own stamped session, or in that case
from its last session on or before that day, to its last session on or before
`horizon_ends`; it's accumulating and priced in EUR, so its price is its whole
return.

Only what was known after the decision counts: closes come from the cached
candles of those exact sessions (split-adjusted, so a split inside the
horizon rescales both ends alike), and nothing after `horizon_ends` is read.
A `buy` is right when the excess return is above 0, a `pass` when it's 0 or
below.

A close that was never published (its session is before `awaited`, see
`late_sessions`) is replaced by the last close before it, for the stock and
for the benchmark; dividends then count from and up to the closes used.

A closed paper position is scored as a trade: its return is the exit's P&L
(EUR, after both legs' costs, dividends included) over what went in, the
fill's value plus the buy leg's costs. The benchmark runs from its close on
its last session before the fill session (the fill happened during that
session) to its last session on or before the exit session. A hit closed at
its target; realised R is the P&L over the plan's risk. Pure functions, no
I/O.

"""

from collections.abc import Sequence
from datetime import date, datetime, timedelta

from fartt.data import (
    FX_SUFFIX,
    Candle,
    Dividend,
    calendar_for,
    next_session_to_open,
    session_after,
    session_on_or_before,
    sessions_in_range,
)
from fartt.journal import (
    BENCHMARK,
    BenchmarkScore,
    Decision,
    Exit,
    Fill,
    Leg,
    PlanScore,
    Score,
)
from fartt.late_sessions import last_before

# How far back a rate may come from when Yahoo has no FX candle on the day.
RATE_LOOKBACK_DAYS = 5

PRICE_DECIMALS = 4
RATE_DECIMALS = 6
RETURN_DECIMALS = 6


class Unscorable(Exception):
    """
    A call that can't be scored yet: `str()` is the reason, and `ticker`
    the stock, benchmark or exchange rate whose close is missing.

    """

    def __init__(self, ticker: str, reason: str) -> None:
        super().__init__(reason)
        self.ticker = ticker


def score_call(
    decision: Decision,
    candles: Sequence[Candle],
    dividends: Sequence[Dividend],
    benchmark: Sequence[Candle],
    rates: Sequence[Candle] | None,
    scored_at: datetime,
    awaited: date = date.min,
    benchmark_awaited: date = date.min,
) -> Score:
    """
    Score `decision` from the stock's cached `candles` and `dividends`, the
    benchmark's cached candles and, for a stock not priced in EUR, the cached
    candles of its exchange rate (`None` for a EUR stock). Raises
    `Unscorable` naming the close or rate that's missing. `awaited` and
    `benchmark_awaited` are each ticker's `late_sessions.awaited_from`.

    """
    start, benchmark_start = _scored_from(decision)
    end = decision.horizon_ends
    first, start_close = _close(decision.ticker, candles, start, awaited)
    last, end_close = _close(decision.ticker, candles, end, awaited)
    benchmark_end = session_on_or_before(calendar_for(BENCHMARK), end)
    _, benchmark_start_close = _close(
        BENCHMARK, benchmark, benchmark_start, benchmark_awaited
    )
    _, benchmark_end_close = _close(
        BENCHMARK, benchmark, benchmark_end, benchmark_awaited
    )
    start_rate = end_rate = None
    if rates is not None:
        start_rate = rate_on(decision.currency, rates, start)
        end_rate = rate_on(decision.currency, rates, end)

    paid = round(
        sum(d.amount for d in dividends if first < d.date <= last), PRICE_DECIMALS
    )
    stock_return = round(
        (end_close + paid) / (end_rate or 1) / (start_close / (start_rate or 1)) - 1,
        RETURN_DECIMALS,
    )
    benchmark_return = round(
        benchmark_end_close / benchmark_start_close - 1, RETURN_DECIMALS
    )
    excess = round(stock_return - benchmark_return, RETURN_DECIMALS)
    return Score(
        decision_id=decision.id,
        scored_at=scored_at,
        start=Leg(session=start, close=start_close, rate=start_rate),
        end=Leg(session=end, close=end_close, rate=end_rate),
        dividends=paid,
        return_=stock_return,
        benchmark=BenchmarkScore(
            ticker=BENCHMARK,
            start=Leg(session=benchmark_start, close=benchmark_start_close),
            end=Leg(session=benchmark_end, close=benchmark_end_close),
            return_=benchmark_return,
        ),
        excess_return=excess,
        right=excess > 0 if decision.direction == "buy" else excess <= 0,
    )


def _scored_from(decision: Decision) -> tuple[date, date]:
    """The sessions whose closes the stock's and the benchmark's returns start from."""
    following = session_after(decision.exchange, decision.decision_session, 1)
    if next_session_to_open(decision.exchange, decision.recorded_at) <= following:
        return decision.decision_session, decision.benchmark.session
    return following, session_on_or_before(calendar_for(BENCHMARK), following)


def score_plan(
    decision: Decision,
    fill: Fill,
    exit: Exit,
    benchmark: Sequence[Candle],
    scored_at: datetime,
    benchmark_awaited: date = date.min,
) -> PlanScore:
    """
    Score `decision`'s closed position from its `fill` and `exit` lines and
    the benchmark's cached candles. Raises `Unscorable` naming the benchmark
    when one of its closes is missing.

    """
    plan = decision.plan
    if plan is None:
        raise ValueError(f"call #{decision.id} has no plan to score")
    calendar = calendar_for(BENCHMARK)
    start = session_on_or_before(calendar, fill.session - timedelta(days=1))
    end = session_on_or_before(calendar, exit.session)
    _, start_close = _close(BENCHMARK, benchmark, start, benchmark_awaited)
    _, end_close = _close(BENCHMARK, benchmark, end, benchmark_awaited)

    trade_return = round(exit.pnl / (fill.value + fill.costs.total), RETURN_DECIMALS)
    benchmark_return = round(end_close / start_close - 1, RETURN_DECIMALS)
    return PlanScore(
        decision_id=decision.id,
        scored_at=scored_at,
        return_=trade_return,
        benchmark=BenchmarkScore(
            ticker=BENCHMARK,
            start=Leg(session=start, close=start_close),
            end=Leg(session=end, close=end_close),
            return_=benchmark_return,
        ),
        excess_return=round(trade_return - benchmark_return, RETURN_DECIMALS),
        hit=exit.reason == "target",
        realised_r=round(exit.pnl / plan.risk, RETURN_DECIMALS),
        reason=exit.reason,
        holding_sessions=len(
            sessions_in_range(decision.exchange, fill.session, exit.session)
        ),
    )


def closes_carried(candles: Sequence[Candle], *legs: Leg) -> list[date]:
    """The sessions of `legs` scored on an earlier close: never published."""
    cached = {candle.date for candle in candles}
    return [leg.session for leg in legs if leg.session not in cached]


def _close(
    ticker: str, candles: Sequence[Candle], day: date, awaited: date
) -> tuple[date, float]:
    """`day`'s close, or the last before it when `day` is before `awaited`; its session."""
    found = next((c for c in candles if c.date == day), None)
    if found is None and day < awaited:
        found = last_before(candles, day)
    if found is not None:
        return found.date, round(found.close, PRICE_DECIMALS)
    raise Unscorable(
        ticker, f"{ticker}'s close for {day.isoformat()} isn't available yet"
    )


def rate_on(currency: str, rates: Sequence[Candle], day: date) -> float:
    """
    The rate's close on `day`, or the latest in the `RATE_LOOKBACK_DAYS`
    before it when Yahoo has none on the day, once the rate's candles have
    reached `day` (before that, the day's own close may still come).

    """
    if not rates or max(c.date for c in rates) < day:
        raise Unscorable(
            f"EUR{currency}{FX_SUFFIX}",
            f"the EUR/{currency} rate for {day.isoformat()} isn't available yet",
        )
    earliest = day - timedelta(days=RATE_LOOKBACK_DAYS)
    within = [c for c in rates if earliest <= c.date <= day]
    if not within:
        raise Unscorable(
            f"EUR{currency}{FX_SUFFIX}",
            f"there's no EUR/{currency} rate within {RATE_LOOKBACK_DAYS} days "
            f"before {day.isoformat()}",
        )
    return round(max(within, key=lambda c: c.date).close, RATE_DECIMALS)
