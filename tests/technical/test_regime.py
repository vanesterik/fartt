import math
from datetime import timedelta

import pytest

from fartt.technical import calculate_indicators, calculate_regime
from tests.technical.test_indicators import START, candles

UP = [100 + 0.05 * i for i in range(300)]
DOWN = [200 - 0.05 * i for i in range(300)]
WILD_UP = [close + 2 * (i % 2) for i, close in enumerate(UP)]  # volatility 0.2822
WILD_DOWN = [close + 4 * (i % 2) for i, close in enumerate(DOWN)]  # volatility 0.3474
ON_AVERAGE = sum(UP[-200:-1]) / 199  # as the last close, it equals the SMA 200
# Turns often, both ways, between all three states (18 turns at 0.5).
WAVE = [100 + 20 * math.sin(i / 40) + 3 * math.sin(i * 1.7) for i in range(600)]


@pytest.mark.parametrize(
    ("closes", "state"),
    [
        (UP, "risk_on"),
        ([*UP[:-1], ON_AVERAGE], "risk_on"),
        (DOWN, "risk_off"),
        (WILD_DOWN, "risk_off"),
        ([*UP[:-1], 108.0], "caution"),  # Below a rising average
        ([*DOWN[:-1], 191.0], "caution"),  # Above a falling one
        ([100.0] * 300, "caution"),  # Flat
    ],
)
def test_the_state_follows_the_rule(closes: list[float], state: str) -> None:
    # @AC2
    assert calculate_regime(candles(closes), 0.25).state == state


def test_risk_off_holds_with_high_volatility() -> None:
    # @AC2
    regime = calculate_regime(candles(WILD_DOWN), 0.25)

    assert regime.volatility is not None
    assert regime.volatility.value == 0.3474
    assert regime.volatility.high is True
    assert regime.state == "risk_off"


@pytest.mark.parametrize(
    ("threshold", "state", "high"),
    [(0.2822, "risk_on", False), (0.2821, "caution", True)],
)
def test_high_volatility_turns_risk_on_into_caution(
    threshold: float, state: str, high: bool
) -> None:
    # @AC3
    regime = calculate_regime(candles(WILD_UP), threshold)

    assert regime.volatility is not None
    assert regime.volatility.value == 0.2822
    assert regime.volatility.high is high
    assert regime.state == state


def test_volatility_matches_a_hand_computation() -> None:
    closes = [100.0 + i % 2 for i in range(21)]

    volatility = calculate_regime(candles(closes), 0.25).volatility

    # ln(1.01) * sqrt(20 / 19) * sqrt(252)
    assert volatility is not None
    assert volatility.value == 0.1621


def test_the_average_equals_get_indicators() -> None:
    regime = calculate_regime(candles(WILD_UP), 0.25)
    indicators = calculate_indicators(candles(WILD_UP))

    assert regime.sma_200 == indicators.sma_200
    assert regime.close == indicators.close


def test_205_sessions_are_enough_and_204_are_not() -> None:
    # @AC5
    enough = calculate_regime(candles(UP[:205]), 0.25)
    short = calculate_regime(candles(UP[:204]), 0.25)

    assert (enough.state, enough.note) == ("risk_on", None)
    assert (short.state, short.sma_200) == (None, None)
    assert short.volatility is not None
    assert short.note is not None
    assert "205 sessions" in short.note
    assert "204 are cached" in short.note


def test_volatility_needs_21_closes() -> None:
    enough = calculate_regime(candles(UP[:21]), 0.25)
    short = calculate_regime(candles(UP[:20]), 0.25)

    assert enough.volatility is not None
    assert short.volatility is None
    assert short.note is not None
    assert "volatility needs 21 sessions, 20 are cached" in short.note


def test_a_zero_close_leaves_volatility_out() -> None:
    # Above a rising average, so only the volatility keeps it from risk_on.
    regime = calculate_regime(candles([*UP[:-10], 0.0, *UP[-9:]]), 0.25)

    assert regime.volatility is None
    assert regime.state == "caution"
    assert regime.note is not None
    assert "volatility is undefined" in regime.note


@pytest.mark.parametrize(
    ("closes", "state", "since", "previous"),
    [
        ([*UP[:-1], 108.0], "caution", 299, "risk_on"),  # On the last session
        ([*UP[:-3], 108.0, 108.0, 108.0], "caution", 297, "risk_on"),
        ([*DOWN[:-1], 191.0], "caution", 299, "risk_off"),
        (UP, "risk_on", 204, None),  # Since the first that can be judged
        (UP[:205], "risk_on", 204, None),  # The only one that can be judged
    ],
)
def test_since_is_the_first_session_of_the_current_run(
    closes: list[float], state: str, since: int, previous: str | None
) -> None:
    # @AC6
    regime = calculate_regime(candles(closes), 0.25)

    assert regime.state == state
    assert regime.since == START + timedelta(days=since)
    assert regime.previous_state == previous


def test_since_agrees_with_judging_every_session_on_its_own() -> None:
    # @AC6
    series = candles(WAVE)
    states: list[str | None] = []
    for count in range(205, len(series) + 1):
        regime = calculate_regime(series[:count], 0.5)
        states.append(regime.state)
        start = len(states) - 1
        while start > 0 and states[start - 1] == regime.state:
            start -= 1
        assert regime.since == series[204 + start].date
        assert regime.previous_state == (states[start - 1] if start else None)
    assert set(states) == {"risk_on", "caution", "risk_off"}


def test_without_a_state_there_is_no_since() -> None:
    # @AC6
    regime = calculate_regime(candles(UP[:204]), 0.25)

    assert (regime.state, regime.since, regime.previous_state) == (None, None, None)
