import pytest

from fartt.technical import calculate_indicators, calculate_regime
from tests.technical.test_indicators import candles

UP = [100 + 0.05 * i for i in range(300)]
DOWN = [200 - 0.05 * i for i in range(300)]
WILD_UP = [close + 2 * (i % 2) for i, close in enumerate(UP)]  # volatility 0.2822
WILD_DOWN = [close + 4 * (i % 2) for i, close in enumerate(DOWN)]  # volatility 0.3474
ON_AVERAGE = sum(UP[-200:-1]) / 199  # as the last close, it equals the SMA 200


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
