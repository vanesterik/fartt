"""
Paper trading a plan on the daily candles.

A recorded buy's plan is a limit buy at its entry, live from the first
session of the stock's exchange that opens after the call was recorded, for
`valid_for` sessions, never past the call's `horizon_ends`. The first window
session whose low reaches the entry fills it: at the open when the session
opened at or below the entry, else at the entry. A window without such a
session expires the order once its last session is cached.

A filled position closes on the first session that, in this order, opens
at or below the stop (at the open, with the slippage beyond the stop) or at
or above the target (at the open), reaches the stop with its low (at the
stop, also when the high reached the target: daily candles don't say which
came first) or the target with its high (at the target), or is the call's
`horizon_ends` (at its close). On the fill session itself the target
doesn't count, since its high may have come before the dip that filled the
order; a fill at an open already at or below the stop closes at once at
that open.

Every session is settled in its own prices, so the result is the same
whenever the plan is settled. Cached candles and dividends are on today's
scale: the splits after a session are taken back out of them. The plan's
prices are divided by the splits after `based_on` up to the session and its
shares multiplied by them; part of a share is kept. A fill or exit so holds
the price and shares that traded on its day, and no later split changes it.

A session still missing from the cache stops the walk while it may yet be
published. One before `awaited` never will be and is passed over as a day
without trading: an order whose last day it was expires, and a position whose
horizon ends on it closes at the last close before it, with the dividends up
to that close (an ex-dividend date after it is still in its price).

Each leg costs what `trade_plan.leg_costs` says on its actual value and is
converted to EUR at its own session's rate, by scoring's rules. Dividends
going ex after the fill session up to and including the exit session are
added gross, at the exit's rate. Pure functions over cached data, no I/O.

"""

from collections.abc import Sequence
from datetime import date, datetime
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

from fartt.data import (
    Candle,
    Dividend,
    Split,
    next_session_to_open,
    session_after,
)
from fartt.fundamentals import split_factor
from fartt.journal import Decision, Exit, ExitReason, Expiry, Fill
from fartt.late_sessions import last_before
from fartt.risk_config import Costs
from fartt.scoring import PRICE_DECIMALS, Unscorable, rate_on
from fartt.trade_plan import CENTS, TradePlan, leg_costs

PositionState = Literal["waiting", "open", "expired", "closed"]


class Position(BaseModel):
    """A call's paper position as the journal holds it."""

    state: PositionState = Field(
        description=(
            "waiting: the limit order is live, not filled; open: filled; "
            "closed: exited; expired: not filled within its window."
        )
    )
    fill: Fill | None = Field(description="The fill; null until filled.")
    exit: Exit | None = Field(description="The exit; null until closed.")
    expiry: Expiry | None = Field(
        description="The expiry; null unless the order expired."
    )


class Blocked(NamedTuple):
    """Why a plan can't advance: `ticker` is the stock or rate that's missing."""

    ticker: str
    reason: str


class Settled(NamedTuple):
    """What settling a plan found: the lines to write, and why it stopped short."""

    fill: Fill | None
    expiry: Expiry | None
    exit: Exit | None
    blocked: Blocked | None
    skipped: tuple[date, ...] = ()  # Never published: passed as no trading


def position_state(
    fill: Fill | None, expiry: Expiry | None, exit: Exit | None
) -> PositionState:
    if exit is not None:
        return "closed"
    if expiry is not None:
        return "expired"
    return "open" if fill is not None else "waiting"


def order_window(decision: Decision, plan: TradePlan) -> tuple[date, date]:
    """The first and last session the plan's limit order is live."""
    exchange = decision.exchange
    first = next_session_to_open(exchange, decision.recorded_at)
    last = session_after(exchange, first, plan.valid_for - 1)
    return first, min(last, decision.horizon_ends)


def _price(value: float) -> float:
    return round(value, PRICE_DECIMALS)


class PlanLevels(NamedTuple):
    """A plan's prices and shares on the scale of one session."""

    entry: float
    stop: float
    target: float
    shares: float  # Can hold a fraction after a split


def _factor(splits: Sequence[Split], after: date, until: date) -> float:
    """What the splits after `after`, up to and including `until`, multiply shares by."""
    return split_factor([s for s in splits if s.date <= until], after)


def plan_levels(
    plan: TradePlan, splits: Sequence[Split], until: date | None = None
) -> PlanLevels:
    """
    The plan after the splits since `based_on`, up to and including `until`
    (every known one without it); as recorded when there are none.

    """
    factor = _factor(splits, plan.based_on, until or date.max)
    if factor == 1.0:
        return PlanLevels(plan.entry, plan.stop, plan.target, plan.shares)
    return PlanLevels(
        _price(plan.entry / factor),
        _price(plan.stop / factor),
        _price(plan.target / factor),
        plan.shares * factor,
    )


def _as_traded(candle: Candle, splits: Sequence[Split]) -> Candle:
    """`candle` in its own session's prices: the splits after it taken back out."""
    factor = split_factor(splits, candle.date)
    open_, high, low, close = (_price(p * factor) for p in candle[1:5])
    return candle._replace(open=open_, high=high, low=low, close=close)


def _exit_rule(
    candle: Candle, levels: PlanLevels, fill: Fill, horizon_ends: date
) -> tuple[ExitReason, float, bool] | None:
    """The reason, price and whether at the open, if `candle` closes the position."""
    open_, high, low, close = candle[1:5]
    stop, target = levels.stop, levels.target
    if candle.date == fill.session:
        if fill.price <= stop:
            return "stop", fill.price, True
        if low <= stop:
            return "stop", stop, False
    else:
        if open_ <= stop:
            return "stop", open_, True
        if open_ >= target:
            return "target", open_, True
        if low <= stop:
            return "stop", stop, False
        if high >= target:
            return "target", target, False
    if candle.date == horizon_ends:
        return "horizon", close, False
    return None


def settle_plan(
    decision: Decision,
    plan: TradePlan,
    fill: Fill | None,
    candles: Sequence[Candle],
    dividends: Sequence[Dividend],
    splits: Sequence[Split],
    rates: Sequence[Candle] | None,
    costs: Costs,
    newest: date,
    settled_at: datetime,
    awaited: date = date.min,
) -> Settled:
    """
    Walk `plan` session by session, from its window's first session or the
    stored `fill`'s session, up to `newest` (the exchange's newest closed
    session) or the call's `horizon_ends`. Returns the fill, expiry or exit
    the cached sessions settle (a fill only when it's new), and why the walk
    stopped short, if it did: a candle or rate not cached. `rates` is the
    `fx_pair`'s candles, `None` for EUR. A session missing before `awaited`
    (`late_sessions.awaited_from`) is passed over and listed in `skipped`.

    """
    ticker, exchange = decision.ticker, decision.exchange
    first, until = order_window(decision, plan)
    day = fill.session if fill is not None else first
    last = min(newest, decision.horizon_ends)
    if day > last:
        return Settled(None, None, None, None)
    leg_exchange = costs.exchanges[exchange]

    def rate(session: date) -> float | None:
        return None if rates is None else rate_on(decision.currency, rates, session)

    def values(price: float, shares: float, rate: float | None) -> tuple[float, float]:
        """The leg's value in the stock's currency, and in EUR to the cent."""
        value = shares * price
        return value, round(value / (rate or 1.0), CENTS)

    by_day = {candle.date: candle for candle in candles}
    new_fill: Fill | None = None
    skipped: list[date] = []
    while day <= last:
        candle = by_day.get(day)
        # What a position closes at when its horizon's session never comes.
        before = last_before(candles, day) if candle is None else None
        closing = fill is not None and day == decision.horizon_ends
        if candle is None and (day >= awaited or (closing and before is None)):
            return Settled(
                new_fill,
                None,
                None,
                Blocked(
                    ticker,
                    f"{ticker}'s candle for {day.isoformat()} isn't available yet",
                ),
                tuple(skipped),
            )
        if candle is None:
            skipped.append(day)
        else:
            candle = _as_traded(candle, splits)
        levels = plan_levels(plan, splits, day)
        if fill is None:
            if candle is not None and candle.low <= levels.entry:
                at_open = candle.open <= levels.entry
                price = candle.open if at_open else levels.entry
                try:
                    fill_rate = rate(day)
                except Unscorable as error:
                    return Settled(
                        None,
                        None,
                        None,
                        Blocked(error.ticker, str(error)),
                        tuple(skipped),
                    )
                value, eur = values(price, levels.shares, fill_rate)
                fill = new_fill = Fill(
                    decision_id=decision.id,
                    settled_at=settled_at,
                    session=day,
                    price=price,
                    at_open=at_open,
                    shares=levels.shares,
                    rate=fill_rate,
                    value=eur,
                    costs=leg_costs(
                        value, fill_rate, decision.currency, leg_exchange, costs, "buy"
                    ),
                )
            elif day == until:
                expiry = Expiry(
                    decision_id=decision.id, settled_at=settled_at, session=day
                )
                return Settled(None, expiry, None, None, tuple(skipped))
        if fill is not None:
            ex_until = day
            if candle is not None:
                rule = _exit_rule(candle, levels, fill, decision.horizon_ends)
            elif before is not None and day == decision.horizon_ends:
                # No trading: the last close before it, in that day's prices.
                ex_until = before.date
                close = _as_traded(before._replace(date=day), splits).close
                rule = ("horizon", close, False)
            else:
                rule = None
            if rule is not None:
                reason, price, at_open = rule
                try:
                    exit_rate = rate(day)
                except Unscorable as error:
                    return Settled(
                        new_fill,
                        None,
                        None,
                        Blocked(error.ticker, str(error)),
                        tuple(skipped),
                    )
                shares = fill.shares * _factor(splits, fill.session, day)
                value, eur = values(price, shares, exit_rate)
                sell = leg_costs(
                    value, exit_rate, decision.currency, leg_exchange, costs, "sell"
                )
                # Dividends are cached on today's scale, as the candles are.
                paid = _price(
                    sum(
                        d.amount for d in dividends if fill.session < d.date <= ex_until
                    )
                    * split_factor(splits, day)
                )
                income = round(shares * paid / (exit_rate or 1.0), CENTS)
                exit = Exit(
                    decision_id=decision.id,
                    settled_at=settled_at,
                    session=day,
                    reason=reason,
                    price=price,
                    at_open=at_open,
                    slippage=_price(levels.stop - price)
                    if reason == "stop" and at_open
                    else 0.0,
                    rate=exit_rate,
                    value=eur,
                    costs=sell,
                    dividends=income,
                    pnl=round(
                        eur - fill.value + income - fill.costs.total - sell.total, CENTS
                    ),
                )
                return Settled(new_fill, None, exit, None, tuple(skipped))
        day = session_after(exchange, day, 1)
    return Settled(new_fill, None, None, None, tuple(skipped))
