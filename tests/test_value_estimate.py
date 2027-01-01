"""The estimate of `fartt.value_estimate`, on the example company of `tests.fakes`."""

from typing import Any

import pytest

from fartt.data import Fundamentals
from fartt.value_estimate import (
    AssumptionRefused,
    ValueEstimate,
    calculate_value_estimate,
    check_assumptions,
    modelled_value,
)
from tests.fakes import (
    MILLION,
    cash_flow_ttm,
    cash_flow_years,
    income_years,
    stock_fundamentals,
)
from tests.test_fundamentals import figures

CLOSE = 125.0
MARKET_VALUE = 8000 * MILLION
NO_CASH = "not meaningful: free cash flow is zero or negative"
TOO_FEW = "fewer than three consecutive fiscal years"


def estimate(
    data: Fundamentals | None = None,
    discount_rate: float = 0.09,
    long_term_growth: float = 0.025,
    growth: float | None = None,
    **changes: Any,
) -> ValueEstimate:
    return calculate_value_estimate(
        figures(data, close=CLOSE, **changes),
        CLOSE,
        check_assumptions(discount_rate, long_term_growth, growth),
    )


def reasons(result: ValueEstimate) -> dict[str, str]:
    return {m.field: m.reason for m in result.missing}


def free(latest: float | None) -> Fundamentals:
    return stock_fundamentals(cash_flow_ttm=cash_flow_ttm(free=latest))


def yearly(*amounts: float | None) -> Fundamentals:
    return stock_fundamentals(cash_flow_years=cash_flow_years(free=list(amounts)))


def test_the_model_sums_ten_years_and_what_comes_after() -> None:  # @AC1
    flow, value = 100.0, 0.0
    growths = [0.10] * 5 + [0.085, 0.07, 0.055, 0.04, 0.025]
    for year, growth in enumerate(growths, 1):
        flow *= 1 + growth
        value += flow / 1.09**year
    value += flow * 1.025 / 0.065 / 1.09**10

    assert modelled_value(100, 0.10, 0.09, 0.025) == pytest.approx(value)
    # One growth for ever is the textbook perpetuity.
    assert modelled_value(100, 0.02, 0.10, 0.02) == pytest.approx(102 / 0.08)


def test_the_growth_the_price_assumes() -> None:  # @AC1 @AC2
    result = estimate()

    assert result.assumed_growth is not None
    assert result.assumed_growth.model_dump(mode="json") == {
        "low": 0.0943,
        "high": 0.1978,
        "starts": {
            "latest": {
                "cash_flow": 288 * MILLION,
                "period": {"basis": "ttm", "ends": "2026-09-30"},
                "rates": [
                    {"discount_rate": 0.08, "growth": 0.0943},
                    {"discount_rate": 0.09, "growth": 0.1262},
                    {"discount_rate": 0.1, "growth": 0.1553},
                ],
            },
            "average_3y": {
                "cash_flow": 230 * MILLION,
                "period": {"basis": "three_fiscal_years", "ends": "2025-12-31"},
                "rates": [
                    {"discount_rate": 0.08, "growth": 0.1342},
                    {"discount_rate": 0.09, "growth": 0.1675},
                    {"discount_rate": 0.1, "growth": 0.1978},
                ],
            },
        },
    }
    assert result.achieved.model_dump() == {"revenue_1y": 0.1364, "revenue_3y": 0.1447}
    assert (result.value_per_share, result.missing) == (None, [])


@pytest.mark.parametrize(
    ("discount_rate", "long_term_growth"), [(0.09, 0.025), (0.05, 0.03), (0.20, 0.0)]
)
def test_an_assumed_growth_gives_the_market_value_again(
    discount_rate: float, long_term_growth: float
) -> None:  # @AC1 @AC3
    result = estimate(discount_rate=discount_rate, long_term_growth=long_term_growth)

    assert result.assumed_growth is not None
    starts = result.assumed_growth.starts
    for start in (starts.latest, starts.average_3y):
        assert start is not None
        assert [r.discount_rate for r in start.rates] == [
            round(discount_rate + step, 2) for step in (-0.01, 0, 0.01)
        ]
        for at in start.rates:
            assert at.growth is not None
            value = modelled_value(
                start.cash_flow, at.growth, at.discount_rate, long_term_growth
            )
            assert value == pytest.approx(MARKET_VALUE, rel=1e-3)


def test_the_value_per_share_at_a_growth() -> None:  # @AC4
    result = estimate(growth=0.10)

    assert result.value_per_share is not None
    assert result.value_per_share.model_dump(mode="json") == {
        "low": 74.13,
        "high": 129.12,
        "starts": {
            "latest": {
                "cash_flow": 288 * MILLION,
                "period": {"basis": "ttm", "ends": "2026-09-30"},
                "rates": [
                    {"discount_rate": 0.08, "value": 129.12},
                    {"discount_rate": 0.09, "value": 108.15},
                    {"discount_rate": 0.1, "value": 92.82},
                ],
            },
            "average_3y": {
                "cash_flow": 230 * MILLION,
                "period": {"basis": "three_fiscal_years", "ends": "2025-12-31"},
                "rates": [
                    {"discount_rate": 0.08, "value": 103.12},
                    {"discount_rate": 0.09, "value": 86.37},
                    {"discount_rate": 0.1, "value": 74.13},
                ],
            },
        },
    }
    assert result.assumed_growth == estimate().assumed_growth


def test_no_growth_is_still_a_growth_to_value_at() -> None:  # @AC4
    assert estimate(growth=0.0).value_per_share is not None


@pytest.mark.parametrize("latest", [0, -5])
def test_a_start_without_cash_leaves_the_other(latest: float) -> None:  # @AC5
    result = estimate(free(latest), growth=0.10)

    for block in (result.assumed_growth, result.value_per_share):
        assert block is not None
        assert block.starts.latest is None
        assert block.starts.average_3y is not None
    assert result.assumed_growth is not None
    assert (result.assumed_growth.low, result.assumed_growth.high) == (0.1342, 0.1978)
    assert reasons(result) == {
        "assumed_growth.starts.latest": NO_CASH,
        "value_per_share.starts.latest": NO_CASH,
    }


def without(year: int) -> Fundamentals:
    """The example without fiscal year `2022 + year`, in every statement."""
    incomes, flows = list(income_years()), list(cash_flow_years())
    del incomes[year], flows[year]
    return stock_fundamentals(income_years=tuple(incomes), cash_flow_years=tuple(flows))


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (without(2), TOO_FEW),
        (
            stock_fundamentals(
                income_years=income_years()[2:], cash_flow_years=cash_flow_years()[2:]
            ),
            TOO_FEW,
        ),
        (yearly(180, 200, None, 270), "not reported by Yahoo (2024)"),
        (yearly(180, 200, 220, None), "not reported by Yahoo (2025)"),
        (yearly(180, -400, 100, 270), NO_CASH),
    ],
)
def test_an_average_needs_three_years_in_a_row(
    data: Fundamentals, reason: str
) -> None:  # @AC5
    result = estimate(data)

    assert result.assumed_growth is not None
    assert result.assumed_growth.starts.latest is not None
    assert result.assumed_growth.starts.average_3y is None
    assert reasons(result)["assumed_growth.starts.average_3y"] == reason


def test_one_negative_year_counts_in_the_average() -> None:  # @AC5
    result = estimate(yearly(180, -40, 100, 270))

    assert result.assumed_growth is not None
    assert result.assumed_growth.starts.average_3y is not None
    assert result.assumed_growth.starts.average_3y.cash_flow == 110 * MILLION


def test_without_any_cash_flow_there_is_no_range() -> None:  # @AC5
    data = stock_fundamentals(cash_flow_ttm=None, cash_flow_years=())
    result = estimate(data)

    assert result.assumed_growth is not None
    assert (result.assumed_growth.low, result.assumed_growth.high) == (None, None)
    assert reasons(result) == {
        "assumed_growth.starts.latest": "not reported by Yahoo",
        "assumed_growth.starts.average_3y": "not reported by Yahoo (2023, 2024, 2025)",
    }


@pytest.mark.parametrize(
    ("latest", "growths", "reason"),
    [
        (
            5,
            [0.9706, None, None],
            (
                "the price assumes growth above 100% a year "
                "(at a discount rate of 0.09, 0.1)"
            ),
        ),
        (
            50_000,
            [None, None, None],
            (
                "the price assumes growth below -50% a year "
                "(at a discount rate of 0.08, 0.09, 0.1)"
            ),
        ),
    ],
)
def test_a_growth_out_of_reach_is_null_not_the_limit(
    latest: float, growths: list[float | None], reason: str
) -> None:  # @AC5
    result = estimate(free(latest), growth=0.10)

    assert result.assumed_growth is not None
    start = result.assumed_growth.starts.latest
    assert start is not None
    assert [r.growth for r in start.rates] == growths
    assert reasons(result) == {"assumed_growth.starts.latest.rates": reason}
    found = [g for g in growths if g is not None]
    assert result.assumed_growth.high == max([*found, 0.1978])
    assert result.value_per_share is not None
    assert result.value_per_share.starts.latest is not None


@pytest.mark.parametrize("industry", ["banks-regional", "insurance-life"])
def test_a_bank_or_insurer_gets_no_estimate(industry: str) -> None:  # @AC6
    result = estimate(stock_fundamentals(industry=industry), growth=0.10)

    assert (result.assumed_growth, result.value_per_share) == (None, None)
    assert result.achieved.revenue_3y == 0.1447
    assert reasons(result) == {
        "assumed_growth": "not meaningful for a bank or insurer",
        "value_per_share": "not meaningful for a bank or insurer",
    }


def test_without_a_market_value_there_is_no_estimate() -> None:  # @AC6
    result = estimate(stock_fundamentals(currency="USD"))

    reason = "no exchange rate from EUR to USD"
    assert result.assumed_growth is None
    assert reasons(result) == {"market_value": reason, "assumed_growth": reason}


def test_a_market_value_of_zero_gives_no_estimate() -> None:
    result = estimate(stock_fundamentals(market_value=0.0), growth=0.10)

    assert (result.assumed_growth, result.value_per_share) == (None, None)
    assert "market value is zero" in reasons(result)["assumed_growth"]


def test_an_unknown_achieved_growth_has_its_reason() -> None:  # @AC2
    result = estimate(without(2))

    assert result.achieved.revenue_3y is None
    assert reasons(result)["achieved.revenue_3y"] == "too few fiscal years"


@pytest.mark.parametrize(
    "asked",
    [
        (0.05, 0.03, None),
        (0.20, 0.0, -0.50),
        (0.06, 0.04, 1.00),  # 0.06 - 0.04 is a hair under 0.02 in floats
    ],
)
def test_the_ends_of_the_ranges_are_accepted(
    asked: tuple[float, float, float | None],
) -> None:  # @AC3
    got = check_assumptions(*asked)

    assert (got.discount_rate, got.long_term_growth, got.growth) == asked
    assert (got.growth_years, got.fade_years) == (5, 5)


@pytest.mark.parametrize(
    ("asked", "message"),
    [
        ((0.049, 0.02, None), "discount_rate must be from 0.05 to 0.2, not 0.049."),
        ((0.201, 0.02, None), "discount_rate must be from 0.05 to 0.2, not 0.201."),
        (
            (0.09, -0.01, None),
            (
                "long_term_growth must be from 0.0 to 0.04 and at least 0.02 below the "
                "discount_rate (0.09), not -0.01."
            ),
        ),
        (
            (0.05, 0.031, None),
            (
                "long_term_growth must be from 0.0 to 0.04 and at least 0.02 below the "
                "discount_rate (0.05), not 0.031."
            ),
        ),
        ((0.09, 0.025, -0.51), "growth must be from -0.5 to 1.0, not -0.51."),
        ((0.09, 0.025, 1.01), "growth must be from -0.5 to 1.0, not 1.01."),
    ],
)
def test_an_assumption_outside_its_range_names_it(
    asked: tuple[float, float, float | None], message: str
) -> None:  # @AC3
    with pytest.raises(AssumptionRefused) as error:
        check_assumptions(*asked)

    assert str(error.value) == message
