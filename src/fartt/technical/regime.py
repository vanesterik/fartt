"""
A market's regime, judged on the daily closes of its index: risk-off below a
falling 200-day average, risk-on on or above a rising one without high
realised volatility, and caution otherwise. It describes conditions; it
doesn't forecast.

The periods define the measure and are constants here; which index and which
volatility is high are the operator's (`market_config.py`).

"""

from datetime import date
from math import sqrt
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from talib import SMA

from fartt.data import Candle
from fartt.technical.indicators import (
    SLOPE_SESSIONS,
    Array,
    MovingAverage,
    direction_of,
    moving_average,
    round_value,
)

RegimeState = Literal["risk_on", "caution", "risk_off"]

SMA_PERIOD = 200
# Volatility is the deviation of this many daily returns, taken to a year.
VOLATILITY_RETURNS = 20
SESSIONS_PER_YEAR = 252


class Volatility(BaseModel):
    value: float = Field(
        description=(
            "Realised volatility a year, as a fraction: the standard deviation "
            f"of the last {VOLATILITY_RETURNS} daily log returns, times "
            f"√{SESSIONS_PER_YEAR}."
        )
    )
    high: bool = Field(description="Above the operator's threshold.")


class Regime(BaseModel):
    state: RegimeState | None = Field(
        description=(
            "risk_off: below a falling SMA 200. risk_on: on or above a rising "
            "one, without high volatility. caution: anything else. Null when "
            "there's too little history to judge."
        )
    )
    since: date | None = Field(
        default=None,
        description=(
            "The first session of the unbroken run, up to the last session, with "
            "this state; the first that can be judged when it has held since "
            "then. Null without a state."
        ),
    )
    previous_state: RegimeState | None = Field(
        default=None,
        description=(
            "The state on the session before since; null when the state has held "
            "since the first session that can be judged, or without a state."
        ),
    )
    close: float = Field(description="The last session's close.")
    sma_200: MovingAverage | None = Field(
        description="The close against its 200-day average."
    )
    volatility: Volatility | None = Field(
        description="Null when there's too little history or a close of 0."
    )
    note: str | None = Field(default=None, description="Why something is null.")


def _volatility(closes: Array, high_volatility: float) -> Volatility | None:
    """
    The volatility of the last of `closes`; None with too few of them or a close
    of 0 or below among those it rests on.

    """
    window = closes[-1 - VOLATILITY_RETURNS :]
    if len(window) <= VOLATILITY_RETURNS or np.any(window <= 0):
        return None
    returns = np.diff(np.log(window))
    value = round_value(float(np.std(returns, ddof=1)) * sqrt(SESSIONS_PER_YEAR))
    return Volatility(value=value, high=value > high_volatility)


def _state_at(
    closes: Array, averages: Array, session: int, high_volatility: float
) -> RegimeState:
    """The state on `closes` up to and including index `session`."""
    # Rounded as moving_average rounds, so both read a touch the same way.
    below = round_value(closes[session]) < round_value(averages[session])
    slope = direction_of(averages[session], averages[session - SLOPE_SESSIONS])
    if below and slope == "falling":
        return "risk_off"
    if not below and slope == "rising":
        volatility = _volatility(closes[: session + 1], high_volatility)
        if volatility is not None and not volatility.high:
            return "risk_on"
    return "caution"


def _since(
    closes: Array, averages: Array, high_volatility: float
) -> tuple[int, RegimeState | None]:
    """
    The index of the first session of the run of the last session's state, and
    the state before it; None when the run reaches the first session that can
    be judged.

    """
    # TA-Lib's average at an index depends only on the closes up to it, so one
    # array over the whole history serves every session.
    first = SMA_PERIOD + SLOPE_SESSIONS - 1
    start = len(closes) - 1
    state = _state_at(closes, averages, start, high_volatility)
    while start > first:
        previous = _state_at(closes, averages, start - 1, high_volatility)
        if previous != state:
            return start, previous
        start -= 1
    return start, None


def calculate_regime(candles: list[Candle], high_volatility: float) -> Regime:
    """
    The regime as of the last of `candles` (oldest first), with the close
    against its SMA 200 and the realised volatility it rests on.
    `high_volatility` is the volatility above which a market isn't risk-on.

    """
    count = len(candles)
    closes = np.array([c.close for c in candles], dtype=np.float64)
    notes: list[str] = []

    average = None
    state = None
    since = None
    previous_state = None
    needs = SMA_PERIOD + SLOPE_SESSIONS
    if count >= needs:
        # Over the whole history, so it equals get_indicators' to the digit.
        averages = SMA(closes, timeperiod=SMA_PERIOD)
        average = moving_average(closes, averages)
        state = _state_at(closes, averages, count - 1, high_volatility)
        index, previous_state = _since(closes, averages, high_volatility)
        since = candles[index].date
    else:
        notes.append(f"sma_200 needs {needs} sessions, {count} are cached.")

    volatility = _volatility(closes, high_volatility)
    needs = VOLATILITY_RETURNS + 1
    if count < needs:
        notes.append(f"volatility needs {needs} sessions, {count} are cached.")
    elif volatility is None:
        notes.append(
            f"volatility is undefined: a close of 0 or below in the last {needs} "
            "sessions."
        )

    return Regime(
        state=state,
        since=since,
        previous_state=previous_state,
        close=round_value(closes[-1]),
        sma_200=average,
        volatility=volatility,
        note=" ".join(notes) or None,
    )
