"""
A market's regime, judged on the daily closes of its index: risk-off below a
falling 200-day average, risk-on on or above a rising one without high
realised volatility, and caution otherwise. It describes conditions; it
doesn't forecast.

The periods define the measure and are constants here; which index and which
volatility is high are the operator's (`market_config.py`).

"""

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
    close: float = Field(description="The last session's close.")
    sma_200: MovingAverage | None = Field(
        description="The close against its 200-day average."
    )
    volatility: Volatility | None = Field(
        description="Null when there's too little history or a close of 0."
    )
    note: str | None = Field(default=None, description="Why something is null.")


def _state(average: MovingAverage, volatility: Volatility | None) -> RegimeState:
    if average.price_vs == "below" and average.slope == "falling":
        return "risk_off"
    if (
        average.price_vs == "above"
        and average.slope == "rising"
        and volatility is not None
        and not volatility.high
    ):
        return "risk_on"
    return "caution"


def _volatility(closes: Array, high_volatility: float) -> Volatility:
    returns = np.diff(np.log(closes[-1 - VOLATILITY_RETURNS :]))
    value = round_value(float(np.std(returns, ddof=1)) * sqrt(SESSIONS_PER_YEAR))
    return Volatility(value=value, high=value > high_volatility)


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
    needs = SMA_PERIOD + SLOPE_SESSIONS
    if count >= needs:
        # Over the whole history, so it equals get_indicators' to the digit.
        average = moving_average(closes, SMA(closes, timeperiod=SMA_PERIOD))
    else:
        notes.append(f"sma_200 needs {needs} sessions, {count} are cached.")

    volatility = None
    needs = VOLATILITY_RETURNS + 1
    if count < needs:
        notes.append(f"volatility needs {needs} sessions, {count} are cached.")
    elif np.any(closes[-needs:] <= 0):
        notes.append(
            f"volatility is undefined: a close of 0 or below in the last {needs} "
            "sessions."
        )
    else:
        volatility = _volatility(closes, high_volatility)

    return Regime(
        state=None if average is None else _state(average, volatility),
        close=round_value(closes[-1]),
        sma_200=average,
        volatility=volatility,
        note=" ".join(notes) or None,
    )
