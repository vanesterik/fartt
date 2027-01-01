from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any

import pytest

from fartt.data import Candle, Dividend, Split, sessions_in_range
from fartt.journal import Decision, Exit, Expiry, Fill, Positions, Reset
from fartt.portfolio import (
    MAX_RECENT,
    KillSwitch,
    Market,
    Portfolio,
    PositionLimit,
    calculate_portfolio,
    refuse_beyond_free_cash,
    refuse_beyond_open_positions,
    refuse_when_tripped,
    refuse_when_unknown,
)
from fartt.positions import order_window
from fartt.technical import calculate_indicators
from fartt.trade_plan import PlanRefused, leg_costs
from tests.fakes import (
    RISK_CONFIG,
    buy_plan,
    decision_draft,
    exit_line,
    fill_line,
    reset_line,
    stock_candle,
)

# Euronext Amsterdam and NYSE have both closed (plus margin) for 2026-11-05.
NOW = datetime(2026, 11, 5, 23, 0, tzinfo=UTC)
LIMITS = RISK_CONFIG.limits
CAPITAL = LIMITS.starting_capital
COSTS = RISK_CONFIG.costs
XAMS = COSTS.exchanges["XAMS"]
XNYS = COSTS.exchanges["XNYS"]
DAYS = sessions_in_range("XAMS", date(2026, 9, 1), date(2026, 11, 5))
US_DAYS = sessions_in_range("XNYS", date(2026, 9, 1), date(2026, 11, 5))
FX_DAYS = sessions_in_range("24/5", date(2026, 9, 1), date(2026, 11, 5))
LAST = 610.0  # ASML.AS's close on every session but where a test says otherwise


def history(
    days: Sequence[date] = DAYS, closes: Mapping[date, float] | None = None
) -> list[Candle]:
    closes = closes or {}
    return [stock_candle(day, closes.get(day, LAST)) for day in days]


def call(id_: int, **changes: Any) -> Decision:
    """A buy on ASML.AS on 2026-10-29 with its plan (entry 600, stop 580, target 680)."""
    fields: dict[str, Any] = {"plan": buy_plan()}
    return Decision(id=id_, **decision_draft(**(fields | changes)).model_dump())


def us_call(id_: int) -> Decision:
    plan = buy_plan(
        ticker="AAPL", currency="USD", exchange_code="XNYS", rate=1.16,
        rate_session=date(2026, 10, 29),
    )  # fmt: skip
    return call(id_, ticker="AAPL", currency="USD", exchange="XNYS", plan=plan)


def portfolio(
    decisions: Iterable[Decision],
    fills: Iterable[Fill] = (),
    exits: Iterable[Exit] = (),
    expiries: Iterable[Expiry] = (),
    candles: Mapping[str, Sequence[Candle]] | None = None,
    dividends: Mapping[str, Sequence[Dividend]] | None = None,
    not_updated: frozenset[str] = frozenset(),
    reset: Reset | None = None,
    splits: Mapping[str, Sequence[Split]] | None = None,
) -> Portfolio:
    positions = Positions(
        {f.decision_id: f for f in fills},
        {e.decision_id: e for e in expiries},
        {e.decision_id: e for e in exits},
    )
    market = Market(
        candles if candles is not None else {"ASML.AS": history()},
        dividends or {},
        splits or {},
    )
    return calculate_portfolio(
        list(decisions), positions, market, COSTS, LIMITS, NOW, not_updated, reset
    )


def sale(shares: float, price: float, rate: float | None = None) -> float:
    """What selling `shares` at `price` brings in EUR after the sell leg's costs."""
    currency = "EUR" if rate is None else "USD"
    exchange = XAMS if rate is None else XNYS
    costs = leg_costs(shares * price, rate, currency, exchange, COSTS, "sell")
    return round(round(shares * price / (rate or 1.0), 2) - costs.total, 2)


def test_no_plans_is_the_starting_capital() -> None:
    # @AC1
    result = portfolio([])

    totals = result.totals
    assert (totals.cash, totals.free_cash, totals.total_value) == (CAPITAL,) * 3
    assert (totals.open_value, totals.reserved, totals.open_risk) == (0, 0, 0)
    assert (totals.open_positions, totals.waiting_plans) == (0, 0)
    assert (result.open, result.waiting) == ([], [])
    assert (result.closed.count, result.closed.recent) == (0, [])
    assert result.based_on is None


def test_an_open_position_against_its_plan() -> None:
    # @AC2
    result = portfolio([call(1)], fills=[fill_line(1)])

    (held,) = result.open
    atr = calculate_indicators(history()).atr
    assert atr is not None
    value = sale(2, LAST)
    assert (held.id, held.ticker, held.currency, held.shares) == (
        1,
        "ASML.AS",
        "EUR",
        2,
    )
    assert (held.entry, held.stop, held.target) == (600.0, 580.0, 680.0)
    assert (held.last_close, held.based_on, held.rate) == (
        LAST,
        date(2026, 11, 5),
        None,
    )
    assert held.value == value
    assert held.dividends == 0
    assert held.unrealised_pnl == round(value - 1200.0 - 3.6, 2)
    assert held.to_stop == round((LAST - 580.0) / LAST, 4)
    assert held.to_target == round((680.0 - LAST) / LAST, 4)
    assert held.to_stop_atr == round((LAST - 580.0) / atr.value, 4)
    assert held.to_target_atr == round((680.0 - LAST) / atr.value, 4)
    # Filled on Friday 2026-10-30; held through 11-02, 11-03, 11-04 and 11-05.
    assert held.sessions_held == 4
    assert held.horizon_ends == date(2026, 11, 26)
    assert (held.is_current, held.warning) == (True, None)
    assert result.based_on == date(2026, 11, 5)
    assert result.totals.open_positions == 1


def test_the_totals_add_up_to_the_cent() -> None:
    # @AC3
    at_target = exit_line(
        3, reason="target", price=680.0, value=1360.0, dividends=4.0, pnl=156.8
    )
    result = portfolio(
        [call(1), call(2), call(3)],
        fills=[fill_line(1), fill_line(2), fill_line(3)],
        exits=[exit_line(2), at_target],
        dividends={"ASML.AS": [Dividend(date(2026, 11, 3), 1.37)]},
    )

    totals = result.totals
    assert totals.realised_pnl == round(-47.2 + 156.8, 2)
    assert totals.cash == round(
        CAPITAL - 3 * 1203.6 + (1160.0 - 3.6) + (1360.0 - 3.6 + 4.0) + 2.74, 2
    )
    assert round(totals.cash + totals.open_value, 2) == totals.total_value
    assert (
        round(CAPITAL + totals.realised_pnl + totals.unrealised_pnl, 2)
        == totals.total_value
    )


def test_a_waiting_plan_reserves_its_cash() -> None:
    # @AC5
    waiting = call(4)
    plan = waiting.plan
    assert plan is not None

    result = portfolio([waiting])

    reserved = round(plan.position_value + plan.costs.buy.total, 2)
    (listed,) = result.waiting
    assert listed.model_dump() == {
        "id": 4,
        "ticker": "ASML.AS",
        "entry": 600.0,
        "stop": 580.0,
        "target": 680.0,
        "shares": plan.shares,
        "reserved": reserved,
        "valid_until": order_window(waiting, plan)[1],
    }
    totals = result.totals
    assert (totals.cash, totals.reserved) == (CAPITAL, reserved)
    assert totals.free_cash == round(CAPITAL - reserved, 2)
    assert totals.total_value == CAPITAL
    assert totals.waiting_risk == plan.risk
    assert totals.waiting_plans == 1


def test_open_risk_is_the_further_loss_at_the_stops() -> None:
    # @AC9
    result = portfolio(
        [call(1), call(2)],
        fills=[fill_line(1), fill_line(2, shares=3, value=1800.0)],
    )

    expected = (sale(2, LAST) - sale(2, 580.0)) + (sale(3, LAST) - sale(3, 580.0))
    assert result.totals.open_risk == round(expected, 2)


def test_closed_positions_by_reason_and_recent() -> None:
    # @AC10
    exits = [
        exit_line(1, session=date(2026, 10, 30), reason="stop", pnl=-40.0),
        exit_line(2, session=date(2026, 11, 2), reason="target", pnl=150.0),
        exit_line(3, session=date(2026, 11, 3), reason="horizon", pnl=12.5),
        exit_line(4, session=date(2026, 11, 3), reason="stop", pnl=-35.1),
        exit_line(5, session=date(2026, 11, 4), reason="target", pnl=140.0),
        exit_line(6, session=date(2026, 11, 5), reason="horizon", pnl=-3.3),
        exit_line(7, session=date(2026, 11, 2), reason="stop", pnl=-50.0),
    ]
    ids = range(1, 8)

    result = portfolio(
        [call(i) for i in ids], fills=[fill_line(i) for i in ids], exits=exits
    )

    closed = result.closed
    assert closed.count == 7
    assert closed.realised_pnl == round(-40 + 150 + 12.5 - 35.1 + 140 - 3.3 - 50, 2)
    assert (closed.by_reason.stop.count, closed.by_reason.stop.pnl) == (3, -125.1)
    assert (closed.by_reason.target.count, closed.by_reason.target.pnl) == (2, 290.0)
    assert (closed.by_reason.horizon.count, closed.by_reason.horizon.pnl) == (2, 9.2)
    assert len(closed.recent) == MAX_RECENT
    assert [r.id for r in closed.recent] == [6, 5, 4, 3, 7]
    assert closed.recent[0].model_dump() == {
        "id": 6,
        "ticker": "ASML.AS",
        "session": date(2026, 11, 5),
        "reason": "horizon",
        "pnl": -3.3,
    }
    assert result.open == []


def test_a_dividend_while_open_is_in_the_unrealised_pnl() -> None:
    # @AC12
    dividends = [
        Dividend(date(2026, 10, 30), 5.0),  # Ex on the fill session: not held
        Dividend(date(2026, 11, 3), 3.0),
    ]

    result = portfolio(
        [call(1)], fills=[fill_line(1)], dividends={"ASML.AS": dividends}
    )

    (held,) = result.open
    assert held.dividends == 6.0
    assert held.unrealised_pnl == round(sale(2, LAST) + 6.0 - 1200.0 - 3.6, 2)


def test_a_same_session_round_trip_is_closed_only() -> None:
    same_day = exit_line(1, session=date(2026, 10, 30), price=575.0, value=1150.0)

    result = portfolio([call(1)], fills=[fill_line(1)], exits=[same_day])

    assert result.open == []
    assert result.closed.count == 1
    assert result.totals.cash == round(CAPITAL - 1203.6 + 1150.0 - 3.6, 2)


def rates(last: float, last_day: date = date(2026, 11, 5)) -> list[Candle]:
    days = [d for d in FX_DAYS if d < last_day]
    return [Candle(d, 1.16, 1.16, 1.16, 1.16, 0.0) for d in days] + [
        Candle(last_day, last, last, last, last, 0.0)
    ]


def test_a_usd_position_is_valued_at_its_closes_rate() -> None:
    fill = fill_line(1, rate=1.16, value=round(1200 / 1.16, 2))
    candles = {"AAPL": history(US_DAYS), "EURUSD=X": rates(1.15)}

    result = portfolio([us_call(1)], fills=[fill], candles=candles)

    (held,) = result.open
    assert (held.currency, held.rate) == ("USD", 1.15)
    assert held.value == sale(2, LAST, 1.15)
    assert held.warning is None


def test_a_usd_position_without_its_closes_rate_uses_the_one_before() -> None:
    fill = fill_line(1, rate=1.16, value=round(1200 / 1.16, 2))
    candles = {"AAPL": history(US_DAYS), "EURUSD=X": rates(1.14, date(2026, 11, 4))}

    result = portfolio([us_call(1)], fills=[fill], candles=candles)

    (held,) = result.open
    assert held.rate == 1.14
    assert held.value == sale(2, LAST, 1.14)
    assert held.is_current is True
    assert held.warning is not None
    assert "EUR/USD" in held.warning and "2026-11-04" in held.warning


def test_a_ticker_that_couldnt_be_updated_is_valued_on_its_cached_close() -> None:
    # @AC11
    candles = {"ASML.AS": history(DAYS[:-1], {DAYS[-2]: 605.0})}

    result = portfolio(
        [call(1)], fills=[fill_line(1)], candles=candles,
        not_updated=frozenset({"ASML.AS"}),
    )  # fmt: skip

    (held,) = result.open
    assert (held.last_close, held.based_on) == (605.0, date(2026, 11, 4))
    assert held.value == sale(2, 605.0)
    assert held.is_current is False
    assert held.warning is not None
    assert "couldn't bring ASML.AS up to date" in held.warning
    assert "1 session behind" in held.warning
    assert result.stale == ["ASML.AS"]


def test_a_session_not_published_yet_is_not_current() -> None:
    candles = {"ASML.AS": history(DAYS[:-1])}

    result = portfolio([call(1)], fills=[fill_line(1)], candles=candles)

    (held,) = result.open
    assert held.is_current is False
    assert held.warning is not None
    assert "hasn't published 2026-11-05" in held.warning
    assert result.stale == ["ASML.AS"]


def test_without_fills_the_peak_is_the_starting_capital() -> None:
    # @AC8
    totals = portfolio([call(1)]).totals

    assert (totals.peak, totals.peak_session, totals.drawdown) == (CAPITAL, None, 0)


def test_the_peak_is_the_highest_close_since_the_first_fill() -> None:
    # @AC8
    candles = {"ASML.AS": history(closes={date(2026, 11, 2): 700.0})}

    totals = portfolio([call(1)], fills=[fill_line(1)], candles=candles).totals

    peak = round(CAPITAL - 1203.6 + sale(2, 700.0), 2)
    assert (totals.peak, totals.peak_session) == (peak, date(2026, 11, 2))
    assert totals.total_value == round(CAPITAL - 1203.6 + sale(2, LAST), 2)
    assert totals.drawdown == round((peak - totals.total_value) / peak, 4)
    assert totals.drawdown > 0


def test_after_a_close_above_the_earlier_peak_the_drawdown_is_0() -> None:
    # @AC8
    closes = {date(2026, 11, 2): 700.0, date(2026, 11, 5): 720.0}
    candles = {"ASML.AS": history(closes=closes)}

    totals = portfolio([call(1)], fills=[fill_line(1)], candles=candles).totals

    assert totals.peak == totals.total_value
    assert (totals.peak_session, totals.drawdown) == (date(2026, 11, 5), 0)


def test_an_exit_counts_as_cash_on_its_session() -> None:
    # @AC8
    at_target = exit_line(
        1, reason="target", price=680.0, value=1360.0, pnl=152.8
    )  # On 2026-11-02
    lower = {d: 590.0 for d in DAYS if d >= date(2026, 11, 3)}
    candles = {"ASML.AS": history(closes=lower)}

    totals = portfolio(
        [call(1), call(2)],
        fills=[fill_line(1), fill_line(2, session=date(2026, 11, 3))],
        exits=[at_target],
        candles=candles,
    ).totals

    assert (totals.peak, totals.peak_session) == (
        round(CAPITAL + 152.8, 2),
        date(2026, 11, 2),
    )


def test_a_day_whose_rate_isnt_cached_is_skipped() -> None:
    fill = fill_line(1, rate=1.16, value=round(1200 / 1.16, 2))
    candles = {"AAPL": history(US_DAYS), "EURUSD=X": rates(1.14, date(2026, 11, 4))}

    result = portfolio([us_call(1)], fills=[fill], candles=candles)

    assert result.skipped_days == 1


def test_a_session_whose_close_isnt_cached_is_skipped() -> None:
    gap = [d for d in DAYS if d != date(2026, 11, 3)]
    candles = {"ASML.AS": history(gap)}

    result = portfolio([call(1)], fills=[fill_line(1)], candles=candles)

    assert result.skipped_days == 1


def test_a_plan_beyond_the_free_cash_is_refused() -> None:
    # @AC6
    plan = buy_plan()
    each = round(plan.position_value + plan.costs.buy.total, 2)
    fits = portfolio([call(i) for i in range(1, 5)]).totals
    short = portfolio([call(i) for i in range(1, 6)]).totals
    need = round(plan.position_value + plan.costs.buy.total, 2)
    free = round(CAPITAL - 5 * each, 2)

    refuse_beyond_free_cash(plan, fits)
    with pytest.raises(PlanRefused) as refused:
        refuse_beyond_free_cash(plan, short)

    message = str(refused.value)
    assert f"free cash of €{free:,.2f}" in message
    assert f"€{5 * each:,.2f} reserved" in message
    assert f"misses by €{round(need - free, 2):,.2f}" in message


def test_a_position_with_nothing_cached_is_valued_at_its_fill() -> None:
    # The stocks/ cache is safe to delete; an unreachable provider can't refill it.
    result = portfolio(
        [call(1)], fills=[fill_line(1)], candles={"ASML.AS": []},
        not_updated=frozenset({"ASML.AS"}),
    )  # fmt: skip

    (held,) = result.open
    assert (held.last_close, held.based_on) == (600.0, date(2026, 10, 30))
    assert held.value == sale(2, 600.0)
    assert held.is_current is False
    assert held.warning is not None
    assert "Nothing is cached for ASML.AS" in held.warning
    assert (held.to_stop_atr, held.to_target_atr) == (None, None)


# A large position, so a drop in its close moves the portfolio by 16%.
BIG = fill_line(1, shares=10, value=6000.0)


def big_value(close: float) -> float:
    """The portfolio's value with BIG open at `close`."""
    return round(CAPITAL - 6003.6 + sale(10, close), 2)


def big(closes: Mapping[date, float], reset: Reset | None = None) -> Portfolio:
    candles = {"ASML.AS": history(closes=closes)}
    return portfolio([call(1)], fills=[BIG], candles=candles, reset=reset)


def test_a_close_16_percent_below_the_peak_trips_the_switch() -> None:
    # @AC2
    switch = big({date(2026, 11, 5): 400.0}).kill_switch

    peak = big_value(LAST)
    assert switch.tripped is True
    assert switch.tripped_on == date(2026, 11, 5)
    assert switch.drawdown_at_trip == round((peak - big_value(400.0)) / peak, 4)
    assert switch.drawdown_at_trip >= LIMITS.kill_switch_drawdown
    assert switch.threshold == LIMITS.kill_switch_drawdown
    assert switch.drawdown == switch.drawdown_at_trip
    assert switch.last_reset is None


def test_a_drop_short_of_the_threshold_does_not_trip() -> None:
    # @AC2
    switch = big({date(2026, 11, 5): 500.0}).kill_switch

    assert switch.drawdown > 0
    assert (switch.tripped, switch.tripped_on, switch.drawdown_at_trip) == (
        False,
        None,
        None,
    )


def test_a_value_exactly_at_the_threshold_trips() -> None:
    # @AC2
    low = big_value(400.0)
    at = reset_line(session=date(2026, 11, 4), total_value=low / 0.84)
    above = reset_line(session=date(2026, 11, 4), total_value=low / 0.84 - 0.02)

    assert big({date(2026, 11, 5): 400.0}, at).kill_switch.tripped is True
    assert big({date(2026, 11, 5): 400.0}, above).kill_switch.tripped is False


def test_the_switch_stays_tripped_after_the_value_recovers() -> None:
    # @AC2
    closes = {date(2026, 11, 3): 400.0, date(2026, 11, 5): 900.0}

    result = big(closes)

    switch = result.kill_switch
    peak = big_value(LAST)
    assert (switch.tripped, switch.tripped_on) == (True, date(2026, 11, 3))
    # The later high doesn't move the trip's drawdown.
    assert switch.drawdown_at_trip == round((peak - big_value(400.0)) / peak, 4)
    assert (switch.drawdown, result.totals.drawdown) == (0, 0)


def test_after_a_reset_the_peak_starts_at_the_value_at_the_reset() -> None:
    # @AC5
    low = big_value(400.0)
    closes = {d: 400.0 for d in DAYS if d >= date(2026, 11, 3)}
    closes[date(2026, 11, 5)] = 390.0
    reset = reset_line(session=date(2026, 11, 3), total_value=low)

    result = big(closes, reset)

    switch, totals = result.kill_switch, result.totals
    assert switch.tripped is False
    assert (totals.peak, totals.peak_session) == (low, date(2026, 11, 3))
    drawdown = round((low - big_value(390.0)) / low, 4)
    assert switch.drawdown == totals.drawdown == drawdown
    assert switch.last_reset is not None
    assert switch.last_reset.model_dump() == {
        "reset_at": reset.reset_at,
        "session": reset.session,
        "drawdown": reset.drawdown,
        "note": reset.note,
    }
    assert result.newest_valuation == date(2026, 11, 5)


def test_a_new_drop_after_a_reset_trips_again() -> None:
    # @AC5
    low = big_value(400.0)
    closes = {d: 400.0 for d in DAYS if d >= date(2026, 11, 3)}
    closes[date(2026, 11, 5)] = 250.0
    reset = reset_line(session=date(2026, 11, 3), total_value=low)

    switch = big(closes, reset).kill_switch

    assert (switch.tripped, switch.tripped_on) == (True, date(2026, 11, 5))
    assert switch.drawdown_at_trip == round((low - big_value(250.0)) / low, 4)


def test_without_fills_nothing_trips_and_nothing_is_valued() -> None:
    result = portfolio([call(1)])

    assert result.kill_switch.tripped is False
    assert result.newest_valuation is None


def test_the_limit_counts_open_positions_and_waiting_plans() -> None:
    # @AC8
    limits = portfolio([call(1), call(2), call(3)], fills=[fill_line(1)]).limits

    assert limits == PositionLimit(
        max_open_positions=8, open_positions=1, waiting_plans=2, room=5
    )


def test_eight_open_and_waiting_plans_are_refused_and_seven_fit() -> None:
    # @AC1
    fills = [fill_line(i) for i in range(1, 4)]
    seven = portfolio([call(i) for i in range(1, 8)], fills=fills).limits
    eight = portfolio([call(i) for i in range(1, 9)], fills=fills).limits

    refuse_beyond_open_positions(seven)
    with pytest.raises(PlanRefused) as refused:
        refuse_beyond_open_positions(eight)

    assert eight.room == 0
    message = str(refused.value)
    assert "open-position limit of 8" in message
    assert "3 positions are open and 5 plans wait for their entry" in message


def test_a_tripped_switch_refuses_a_plan() -> None:
    # @AC3
    switch = big({date(2026, 11, 5): 400.0}).kill_switch
    calm = big({}).kill_switch

    refuse_when_tripped(calm)
    with pytest.raises(PlanRefused) as refused:
        refuse_when_tripped(switch)

    message = str(refused.value)
    assert "kill switch tripped on 2026-11-05" in message
    assert f"drawdown of {switch.drawdown_at_trip}" in message
    assert "threshold 0.16" in message
    assert "Only the operator can reset it" in message
    assert "task reset-kill-switch" in message
    assert "record nothing for a buy and say why in the report" in message
    assert isinstance(switch, KillSwitch)


TEN_FOR_ONE = [Split(date(2026, 11, 3), 10.0)]
SPLITS = [
    pytest.param(TEN_FOR_ONE, 10.0, id="10-for-1"),
    pytest.param([Split(date(2026, 11, 3), 0.1)], 0.1, id="1-for-10"),
    pytest.param([Split(date(2026, 11, 3), 1.5)], 1.5, id="3-for-2"),
    pytest.param(
        [Split(date(2026, 11, 2), 2.0), Split(date(2026, 11, 4), 5.0)],
        10.0,
        id="two splits",
    ),
]


def rescaled(candles: Sequence[Candle], factor: float) -> list[Candle]:
    """`candles` as Yahoo gives them once splits of `factor` together are known."""
    return [Candle(c.date, *(p / factor for p in c[1:5]), c.volume) for c in candles]


def held_in(
    currency: str,
    factor: float = 1.0,
    splits: Sequence[Split] = (),
    exits: Iterable[Exit] = (),
    closes: Mapping[date, float] | None = None,
) -> Portfolio:
    """10 shares bought at 600 on 2026-10-30, on candles rescaled by `factor`."""
    if currency == "EUR":
        return portfolio(
            [call(1)], fills=[BIG], exits=exits,
            candles={"ASML.AS": rescaled(history(closes=closes), factor)},
            splits={"ASML.AS": splits},
        )  # fmt: skip
    fill = fill_line(1, shares=10, rate=1.16, value=round(6000 / 1.16, 2))
    return portfolio(
        [us_call(1)], fills=[fill], exits=exits,
        candles={
            "AAPL": rescaled(history(US_DAYS, closes), factor),
            "EURUSD=X": rates(1.15),
        },
        splits={"AAPL": splits},
    )  # fmt: skip


@pytest.mark.parametrize("currency", ["EUR", "USD"])
@pytest.mark.parametrize(("splits", "factor"), SPLITS)
def test_a_split_leaves_an_open_positions_value_alone(
    currency: str, splits: list[Split], factor: float
) -> None:
    # @AC1 @AC5
    before = held_in(currency)

    after = held_in(currency, factor, splits)

    for name in ("total_value", "open_value", "unrealised_pnl", "peak", "open_risk"):
        assert getattr(after.totals, name) == pytest.approx(
            getattr(before.totals, name), abs=0.05
        ), name
    assert after.totals.drawdown == pytest.approx(before.totals.drawdown, abs=1e-4)
    assert after.kill_switch.tripped is False


@pytest.mark.parametrize("currency", ["EUR", "USD"])
def test_a_split_after_the_exit_leaves_the_peak_and_the_switch_alone(
    currency: str,
) -> None:
    # @AC2
    exits = [exit_line(1, value=5000.0, pnl=-180.0)]  # On 2026-11-02
    before = held_in(currency, exits=exits)

    after = held_in(currency, 10.0, TEN_FOR_ONE, exits)

    assert after.totals == before.totals
    assert after.kill_switch == before.kill_switch
    assert after.kill_switch.tripped is False


def test_part_of_a_share_after_a_split_is_valued() -> None:
    # @AC5
    result = portfolio(
        [call(1)], fills=[fill_line(1, shares=5, value=3000.0)],
        candles={"ASML.AS": rescaled(history(), 1.5)},
        splits={"ASML.AS": [Split(date(2026, 11, 3), 1.5)]},
    )  # fmt: skip

    (held,) = result.open
    assert held.value == sale(7.5, round(LAST / 1.5, 4))


def test_a_split_on_the_fill_session_counts_as_before_the_fill() -> None:
    # The plan is from before the split, the fill already at the new price.
    result = portfolio(
        [call(1)], fills=[fill_line(1, price=60.0, shares=20)],
        candles={"ASML.AS": rescaled(history(), 10.0)},
        splits={"ASML.AS": [Split(date(2026, 10, 30), 10.0)]},
    )  # fmt: skip

    assert result.totals.open_value == sale(20, 61.0)
    assert result.totals.open_risk == round(sale(20, 61.0) - sale(20, 58.0), 2)


def test_dividends_count_on_the_shares_after_the_split() -> None:
    # @AC4: Yahoo gives every dividend split-adjusted, also one from before it.
    dividends = [
        Dividend(date(2026, 11, 2), 0.5),
        Dividend(date(2026, 11, 4), 0.3),
    ]

    result = portfolio(
        [call(1)], fills=[fill_line(1)],
        candles={"ASML.AS": rescaled(history(), 10.0)},
        dividends={"ASML.AS": dividends},
        splits={"ASML.AS": TEN_FOR_ONE},
    )  # fmt: skip

    (held,) = result.open
    assert held.dividends == 16.0  # 20 shares x 0.80
    assert result.totals.peak == result.totals.total_value


@pytest.mark.parametrize("currency", ["EUR", "USD"])
def test_a_real_fall_on_a_split_stock_still_trips_the_switch(currency: str) -> None:
    # @AC6
    closes = {date(2026, 11, 5): 400.0}
    unsplit = held_in(currency, closes=closes)

    switch = held_in(currency, 10.0, TEN_FOR_ONE, closes=closes).kill_switch

    assert (switch.tripped, switch.tripped_on) == (True, date(2026, 11, 5))
    assert switch == unsplit.kill_switch


def test_an_open_position_is_shown_in_todays_prices_after_a_split() -> None:
    # @AC3
    (before,) = held_in("EUR").open

    (held,) = held_in("EUR", 10.0, TEN_FOR_ONE).open

    assert (held.shares, held.entry, held.stop, held.target) == (100, 60.0, 58.0, 68.0)
    assert held.last_close == 61.0
    assert held.to_stop == round((61.0 - 58.0) / 61.0, 4) == before.to_stop
    assert held.to_target == round((68.0 - 61.0) / 61.0, 4) == before.to_target
    assert held.to_stop_atr == pytest.approx(before.to_stop_atr, abs=0.001)
    assert held.to_target_atr == pytest.approx(before.to_target_atr, abs=0.001)


def test_part_of_a_share_after_a_split_is_shown() -> None:
    # @AC3 @AC5
    result = portfolio(
        [call(1)], fills=[fill_line(1, shares=5, value=3000.0)],
        candles={"ASML.AS": rescaled(history(), 1.5)},
        splits={"ASML.AS": [Split(date(2026, 11, 3), 1.5)]},
    )  # fmt: skip

    (held,) = result.open
    assert (held.shares, held.entry) == (7.5, 400.0)
    assert (held.stop, held.target) == (386.6667, 453.3333)


def test_a_fill_on_the_split_session_is_shown_as_recorded() -> None:
    # Only the plan's stop and target are from before the split.
    result = portfolio(
        [call(1)], fills=[fill_line(1, price=60.0, shares=20)],
        candles={"ASML.AS": rescaled(history(), 10.0)},
        splits={"ASML.AS": [Split(date(2026, 10, 30), 10.0)]},
    )  # fmt: skip

    (held,) = result.open
    assert (held.shares, held.entry, held.stop, held.target) == (20, 60.0, 58.0, 68.0)


def test_a_waiting_plan_is_shown_in_todays_prices_after_a_split() -> None:
    # @AC6
    (before,) = portfolio([call(1)]).waiting

    (listed,) = portfolio(
        [call(1)], splits={"ASML.AS": [Split(date(2026, 11, 3), 1.5)]}
    ).waiting

    assert (listed.entry, listed.stop, listed.target) == (400.0, 386.6667, 453.3333)
    assert listed.shares == before.shares * 1.5
    assert listed.reserved == before.reserved


def closed_big(exit_day: date) -> Exit:
    """BIG sold at its fill price on `exit_day`."""
    return exit_line(1, session=exit_day, price=600.0, value=6000.0, pnl=-7.2)


@pytest.mark.parametrize("closed", [False, True])
def test_a_stock_without_cached_prices_is_named_when_a_day_needs_it(
    closed: bool,
) -> None:
    # @AC1
    exits = [closed_big(date(2026, 11, 4))] if closed else []

    result = portfolio([call(1)], fills=[BIG], exits=exits, candles={"ASML.AS": []})

    assert result.unpriced == ["ASML.AS"]


def test_a_rate_without_cached_prices_is_named() -> None:
    # @AC1
    fill = fill_line(1, rate=1.16, value=round(1200 / 1.16, 2))
    candles = {"AAPL": history(US_DAYS), "EURUSD=X": []}

    result = portfolio([us_call(1)], fills=[fill], candles=candles)

    assert result.unpriced == ["EURUSD=X"]


def test_prices_no_valuation_day_needs_are_not_named() -> None:
    # Sold on the day it was bought, or sold by the last reset.
    same_day = closed_big(BIG.session)
    earlier = closed_big(date(2026, 11, 4))
    reset = reset_line(session=date(2026, 11, 4))

    first = portfolio([call(1)], fills=[BIG], exits=[same_day], candles={})
    second = portfolio([call(1)], fills=[BIG], exits=[earlier], candles={}, reset=reset)

    assert (first.unpriced, second.unpriced) == ([], [])


def test_a_day_not_published_yet_names_nothing() -> None:
    # @AC5
    fill = fill_line(1, rate=1.16, value=round(1200 / 1.16, 2))
    candles = {
        "AAPL": history(US_DAYS[:-1]),
        "EURUSD=X": rates(1.14, date(2026, 11, 3)),
    }

    result = portfolio([us_call(1)], fills=[fill], candles=candles)

    assert result.skipped_days == 2
    assert result.unpriced == []
    assert result.kill_switch.tripped is False


def test_the_switch_is_unknown_without_a_stocks_prices() -> None:
    # @AC2
    result = portfolio([call(1)], fills=[BIG], candles={"ASML.AS": []})

    switch = result.kill_switch
    assert (switch.tripped, switch.tripped_on, switch.drawdown_at_trip) == (
        None,
        None,
        None,
    )


def test_a_trip_on_the_days_that_can_be_valued_is_a_trip() -> None:
    # Call 1 sold at a loss of a fifth; call 2's stock has no prices, on later days.
    loss = exit_line(
        1, session=date(2026, 11, 2), price=400.0, value=4000.0, pnl=-2007.2
    )
    later = fill_line(2, session=date(2026, 11, 3))

    result = portfolio(
        [call(1), call(2, ticker="ADYEN.AS")],
        fills=[BIG, later],
        exits=[loss],
        candles={"ASML.AS": history(), "ADYEN.AS": []},
    )

    assert result.unpriced == ["ADYEN.AS"]
    assert result.kill_switch.tripped is True
    assert result.kill_switch.tripped_on == date(2026, 11, 2)


def test_an_unknown_switch_refuses_a_plan() -> None:
    # @AC3
    unknown = portfolio([call(1)], fills=[BIG], candles={"ASML.AS": []})
    tripped = big({date(2026, 11, 5): 400.0})

    refuse_when_unknown(big({}).kill_switch, [])
    refuse_when_unknown(tripped.kill_switch, ["ADYEN.AS"])  # refuse_when_tripped's
    with pytest.raises(PlanRefused) as refused:
        refuse_when_unknown(unknown.kill_switch, unknown.unpriced)

    message = str(refused.value)
    assert "kill switch can't be judged" in message
    assert "no prices are cached for ASML.AS" in message
    assert "record nothing for a buy and say why in the report" in message
    assert "task reset-kill-switch -- --accept-unknown" in message


# 11 sessions of Amsterdam before 2026-11-05 and 10 before it.
OLD_GAP, AWAITED_GAP = DAYS[-12], DAYS[-11]


def held_through(gap: date, **changes: Any) -> Portfolio:
    """A position from before `gap`, whose session isn't cached; 700 the day before."""
    before = DAYS[DAYS.index(gap) - 1]
    fill = fill_line(1, session=DAYS[-15])
    closes = {before: 700.0}
    candles = {"ASML.AS": history([d for d in DAYS if d != gap], closes)}
    return portfolio([call(1)], fills=[fill], candles=candles, **changes)


def test_a_day_never_published_is_valued_at_the_last_close_before_it() -> None:
    # @AC5
    result = held_through(OLD_GAP)

    assert result.skipped_days == 0
    assert result.carried == {"ASML.AS": [OLD_GAP]}


def test_a_day_still_awaited_is_skipped() -> None:
    # @AC4
    result = held_through(AWAITED_GAP)

    assert result.skipped_days == 1
    assert result.carried == {}


def test_sessions_after_the_last_candle_wait_while_the_ticker_cant_be_updated() -> None:
    # @AC4
    candles = {"ASML.AS": history(DAYS[:-13])}
    fill = fill_line(1, session=DAYS[-15])

    reached = portfolio([call(1)], fills=[fill], candles=candles)
    outage = portfolio(
        [call(1)], fills=[fill], candles=candles, not_updated=frozenset({"ASML.AS"})
    )

    assert reached.carried == {"ASML.AS": [DAYS[-13], DAYS[-12]]}
    assert reached.skipped_days == 11
    assert (outage.carried, outage.skipped_days) == ({}, 13)


def test_a_trip_on_a_day_never_published_survives_an_outage() -> None:
    # @AC5
    # ASML.AS stops the session before, more than 10 sessions ago; ADYEN.AS
    # closes a third down that day only, so the day trips the switch only if
    # ASML.AS can be valued on it, which an outage alone doesn't allow.
    fills = [
        fill_line(id_, session=DAYS[-15], shares=10, value=6000.0) for id_ in (1, 2)
    ]
    candles = {
        "ASML.AS": history(DAYS[:-12]),
        "ADYEN.AS": history(closes={OLD_GAP: 400.0}),
    }
    calls = [call(1), call(2, ticker="ADYEN.AS")]

    up = portfolio(calls, fills=fills, candles=candles)
    outage = portfolio(
        calls, fills=fills, candles=candles, not_updated=frozenset({"ASML.AS"})
    )

    for result in (up, outage):
        switch = result.kill_switch
        assert (switch.tripped, switch.tripped_on) == (True, OLD_GAP)
    assert outage.kill_switch.drawdown_at_trip == up.kill_switch.drawdown_at_trip


def test_a_dividend_on_a_day_never_published_waits_for_the_next_close() -> None:
    # @AC5
    plain = held_through(OLD_GAP)
    paying = held_through(OLD_GAP, dividends={"ASML.AS": [Dividend(OLD_GAP, 50.0)]})

    # The peak is the close of 700 before the gap, which still holds the dividend.
    assert paying.totals.peak == plain.totals.peak
