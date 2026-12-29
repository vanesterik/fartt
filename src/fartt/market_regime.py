"""
The market regime a call was made in, as the server stamps it on the call.

Whether calls made against the market did worse is answered from the state the
server knew when each was recorded, not from one worked out again later, which
would change with `market.toml` or a corrected price history.

"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from fartt.market_config import US_CALENDAR
from fartt.technical import MovingAverage, RegimeState, Volatility

MarketName = Literal["us", "europe"]


def market_of(exchange: str) -> MarketName:
    """The market of a stock listed on `exchange`, a calendar code."""
    return "us" if exchange == US_CALENDAR else "europe"


class MarketRegime(BaseModel):
    """One market, judged on its index."""

    state: RegimeState | None = Field(
        description=(
            "risk_off: below a falling SMA 200. risk_on: on or above a rising "
            "one, without high volatility. caution: anything else. Null when "
            "it can't be judged."
        )
    )
    # Defaulted: a call stamped before these were added has neither.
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
    ticker: str = Field(description="The index the market is judged by.")
    name: str | None = Field(description="Null when nothing is cached.")
    currency: str | None
    based_on: date | None = Field(description="The last cached session (ISO 8601).")
    close: float | None = Field(description="That session's close.")
    sma_200: MovingAverage | None
    volatility: Volatility | None
    is_current: bool = Field(
        description="Whether it rests on the exchange's newest closed session."
    )
    warning: str | None = Field(default=None, description="What's stale, if anything.")
    note: str | None = Field(default=None, description="Why something is null.")


class RegimeStamp(MarketRegime):
    """The regime of a stock's market when a call on it was recorded."""

    market: MarketName = Field(
        description="The stock's market, by where it's listed: us or europe."
    )
    high_volatility: float = Field(
        description="The operator's threshold when the call was recorded."
    )


class RegimeSummary(BaseModel):
    """A stored stamp in brief, as get_decisions lists it."""

    market: MarketName = Field(description="The stock's market: us or europe.")
    state: RegimeState | None = Field(
        description="risk_on, caution or risk_off; null when it couldn't be judged."
    )
    based_on: date | None = Field(description="The session the state is as of.")
    is_current: bool = Field(
        description="Whether that was the newest closed session at the time."
    )

    @classmethod
    def of(cls, stamp: RegimeStamp) -> RegimeSummary:
        return cls.model_validate(stamp.model_dump(include=set(cls.model_fields)))
