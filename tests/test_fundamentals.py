"""The figures of `fartt.fundamentals`, on the example company of `tests.fakes`."""

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

import pytest

from fartt.data import (
    Candle,
    CashFlowStatement,
    Fundamentals,
    IncomeStatement,
    Split,
)
from fartt.fundamentals import (
    FundamentalFigures,
    MissingFigure,
    calculate_fundamentals,
    rate_pairs,
)
from tests.fakes import (
    MILLION,
    balance_sheet,
    cash_flow_ttm,
    cash_flow_years,
    income_ttm,
    income_years,
    stock_candle,
    stock_fundamentals,
)

DAY = date(2026, 10, 29)
EVE = date(2026, 10, 28)
BLOCKS = ("current", "profitability", "growth", "debt", "valuation")
VALUATION = ("market_value", "enterprise_value", "pe", "pb", "ev_to_ebitda")
NOT_REPORTED = "not reported by Yahoo"
BANKING = "not meaningful for a bank or insurer"
LOSS = "not meaningful: a loss"


def figures(
    data: Fundamentals | None = None,
    *,
    close: float = 125.0,
    currency: str = "EUR",
    splits: Sequence[Split] = (),
    rates: Mapping[str, Sequence[Candle]] | None = None,
) -> FundamentalFigures:
    return calculate_fundamentals(
        data or stock_fundamentals(),
        fetched_on=DAY,
        close=stock_candle(DAY, close),
        listing_currency=currency,
        splits=splits,
        rates=rates or {},
    )


def reasons(result: FundamentalFigures) -> dict[str, str]:
    return {m.field: m.reason for m in result.missing}


def millions(*amounts: float) -> list[int]:
    return [round(amount * MILLION) for amount in amounts]


def test_every_measure_equals_its_definition() -> None:  # @AC1
    result = figures()

    years = result.years
    assert [y.ends for y in years] == [date(n, 12, 31) for n in range(2022, 2026)]
    assert [y.revenue for y in years] == millions(1000, 1200, 1320, 1500)
    assert [y.operating_income for y in years] == millions(250, 300, 330, 390)
    assert [y.net_income for y in years] == millions(150, 240, 250, 300)
    assert [y.free_cash_flow for y in years] == millions(180, 200, 220, 270)
    assert [y.operating_margin for y in years] == [0.25, 0.25, 0.25, 0.26]
    assert [y.net_margin for y in years] == [0.15, 0.2, 0.1894, 0.2]
    assert result.current.model_dump() == {
        "revenue": 1600 * MILLION,
        "operating_income": 432 * MILLION,
        "net_income": 320 * MILLION,
        "free_cash_flow": 288 * MILLION,
        "operating_margin": 0.27,
        "net_margin": 0.2,
    }
    assert result.profitability.model_dump() == {
        "gross_margin": 0.52,
        "operating_margin": 0.27,
        "net_margin": 0.2,
        "return_on_equity": 0.32,
    }
    assert result.growth.model_dump() == {
        "revenue_1y": 0.1364,
        "revenue_3y": 0.1447,
        "net_income_1y": 0.2,
        "net_income_3y": 0.2599,
    }
    assert result.debt.model_dump() == {
        "total_debt": 250 * MILLION,
        "cash": 150 * MILLION,
        "net_debt": 100 * MILLION,
        "net_debt_to_ebitda": 0.2,
        "debt_to_equity": 0.25,
        "current_ratio": 1.5,
        "interest_cover": 10.0,
    }
    assert result.valuation.model_dump() == {
        "market_value": 8000 * MILLION,
        "enterprise_value": 8100 * MILLION,
        "pe": 25.0,
        "pb": 8.0,
        "ev_to_ebitda": 16.2,
        "fcf_yield": 0.036,
    }
    assert result.missing == []
    assert result.kind == "other"
    assert result.rate_session is None
    assert result.rate_warning is None


def rate(day: date, value: float) -> Candle:
    return stock_candle(day, value)


def test_another_reporting_currency() -> None:  # @AC2
    data = stock_fundamentals(currency="USD")
    eve = {"EURNOK=X": [rate(EVE, 10.0)], "EURUSD=X": [rate(EVE, 1.25)]}

    result = figures(data, currency="NOK", rates=eve)

    assert result.debt.total_debt == 250 * MILLION
    assert result.valuation.market_value == 1000 * MILLION
    assert result.valuation.pe == 3.125
    assert result.valuation.pb == 1.0
    assert result.valuation.ev_to_ebitda == 2.2
    assert result.valuation.fcf_yield == 0.288
    assert result.rate_session == EVE
    assert result.rate_warning is not None and "2026-10-28" in result.rate_warning

    today = {pair: [*days, rate(DAY, days[0].close)] for pair, days in eve.items()}
    result = figures(data, currency="NOK", rates=today)

    assert result.rate_warning is None
    assert result.rate_session == DAY


@pytest.mark.parametrize(
    ("reporting", "listing", "pairs"),
    [
        ("USD", "NOK", ["EURNOK=X", "EURUSD=X"]),
        ("USD", "EUR", ["EURUSD=X"]),
        ("EUR", "EUR", []),
        ("USD", "USD", []),
        (None, "EUR", []),
    ],
)
def test_rate_pairs(reporting: str | None, listing: str, pairs: list[str]) -> None:
    assert rate_pairs(reporting, listing) == pairs


def test_without_a_rate_the_valuation_is_null() -> None:  # @AC2
    result = figures(
        stock_fundamentals(currency="USD"),
        currency="NOK",
        rates={"EURNOK=X": [rate(DAY, 10.0)], "EURUSD=X": []},
    )

    assert set(result.valuation.model_dump().values()) == {None}
    missing = reasons(result)
    for field in (*VALUATION, "fcf_yield"):
        assert missing[f"valuation.{field}"] == "no exchange rate from NOK to USD"
    assert result.debt.net_debt == 100 * MILLION
    assert result.rate_session is None


def test_without_a_reporting_currency_the_valuation_says_so() -> None:
    result = figures(stock_fundamentals(currency=None))

    assert reasons(result)["valuation.pe"] == "the reporting currency isn't known"


@pytest.mark.parametrize("field", ["market_value", "price"])
def test_without_a_market_value_the_valuation_says_so(field: str) -> None:
    result = figures(stock_fundamentals(**{field: None}))

    assert reasons(result)["valuation.market_value"] == NOT_REPORTED


def test_the_market_value_follows_a_split_after_the_fetch() -> None:
    after = [Split(date(2026, 10, 30), 4.0)]
    result = figures(close=31.25, splits=after)

    assert result.valuation.market_value == 8000 * MILLION
    before = [Split(DAY, 4.0), Split(date(2026, 5, 1), 2.0)]
    assert figures(splits=before).valuation.market_value == 8000 * MILLION


@pytest.mark.parametrize(
    ("industry", "kind"),
    [("banks-diversified", "bank"), ("insurance-life", "insurer")],
)
def test_a_bank_gets_only_what_applies(industry: str, kind: str) -> None:  # @AC3
    result = figures(stock_fundamentals(industry=industry))

    assert result.kind == kind
    nulls = {
        "current.free_cash_flow",
        "current.operating_margin",
        "profitability.gross_margin",
        "profitability.operating_margin",
        "debt.net_debt",
        "debt.net_debt_to_ebitda",
        "debt.current_ratio",
        "debt.interest_cover",
        "valuation.enterprise_value",
        "valuation.ev_to_ebitda",
        "valuation.fcf_yield",
    }
    years = {"years.free_cash_flow", "years.operating_margin"}
    assert reasons(result) == dict.fromkeys(nulls | years, BANKING)
    assert result.current.free_cash_flow is None
    assert result.debt.net_debt is None
    assert result.valuation.pe == 25.0
    assert result.valuation.pb == 8.0
    assert result.profitability.return_on_equity == 0.32
    assert result.growth.net_income_1y == 0.2


@pytest.mark.parametrize("industry", ["insurance-brokers", None])
def test_brokers_and_an_unknown_industry_are_other(industry: str | None) -> None:
    assert figures(stock_fundamentals(industry=industry)).kind == "other"


def test_a_missing_line_is_listed_not_zero() -> None:  # @AC3
    result = figures(stock_fundamentals(income_ttm=income_ttm(operating_income=None)))

    assert result.current.operating_income is None
    for field in (
        "current.operating_income",
        "current.operating_margin",
        "profitability.operating_margin",
    ):
        assert MissingFigure(field=field, reason=NOT_REPORTED) in result.missing


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        ([None, 300, None, 390], f"{NOT_REPORTED} (2022, 2024)"),
        ([None, None, None, None], NOT_REPORTED),
    ],
)
def test_a_year_with_a_gap_is_named(  # @AC3
    values: list[float | None], reason: str
) -> None:
    data = stock_fundamentals(income_years=income_years(operating_income=values))

    entries = [m for m in figures(data).missing if m.field == "years.operating_income"]

    assert entries == [MissingFigure(field="years.operating_income", reason=reason)]


@pytest.mark.parametrize(
    "data",
    [
        Fundamentals(income_years=income_years(net_income=[None] * 4)),
        Fundamentals(),
        stock_fundamentals(industry="banks-regional"),
        stock_fundamentals(income_ttm=income_ttm(net_income=-1)),
        stock_fundamentals(currency="USD"),
    ],
)
def test_every_null_has_a_reason(data: Fundamentals) -> None:  # @AC3
    result = figures(data, currency="NOK")

    listed = {m.field for m in result.missing}
    nulls = {
        f"{block}.{field}"
        for block in BLOCKS
        for field, value in getattr(result, block).model_dump().items()
        if value is None
    } | {
        f"years.{field}"
        for year in result.years
        for field, value in year.model_dump().items()
        if value is None
    }
    assert listed == nulls


@pytest.mark.parametrize(
    ("changes", "fields", "reason"),
    [
        ({"income_ttm": income_ttm(net_income=-1)}, ["valuation.pe"], LOSS),
        (
            {"quarterly_balance_sheets": (balance_sheet(equity=0),)},
            [
                "profitability.return_on_equity",
                "debt.debt_to_equity",
                "valuation.pb",
            ],
            "not meaningful: equity is zero or negative",
        ),
        (
            {"income_ttm": income_ttm(ebitda=-1)},
            ["debt.net_debt_to_ebitda", "valuation.ev_to_ebitda"],
            "not meaningful: EBITDA is zero or negative",
        ),
        (
            {"income_years": income_years(interest_expense=[20, 20, 20, 0])},
            ["debt.interest_cover"],
            "not meaningful: no interest expense",
        ),
        (
            {"income_years": income_years(net_income=[150, 240, -5, 300])},
            ["growth.net_income_1y"],
            LOSS,
        ),
        (
            {"income_ttm": income_ttm(revenue=0)},
            ["current.net_margin"],
            "not meaningful: no revenue",
        ),
        (
            {"quarterly_balance_sheets": (balance_sheet(current_liabilities=0),)},
            ["debt.current_ratio"],
            "not meaningful: no current liabilities",
        ),
    ],
)
def test_a_ratio_on_nothing_or_less_is_null(  # @AC3
    changes: dict[str, Any], fields: list[str], reason: str
) -> None:
    missing = reasons(figures(stock_fundamentals(**changes)))

    assert {field: missing.get(field) for field in fields} == dict.fromkeys(
        fields, reason
    )


def test_growth_that_ends_in_a_loss() -> None:
    data = stock_fundamentals(
        income_years=income_years(net_income=[150, 240, 250, -30])
    )

    result = figures(data)

    assert result.growth.net_income_3y is None
    assert reasons(result)["growth.net_income_3y"] == LOSS
    assert result.growth.net_income_1y == -1.12


def test_growth_needs_its_years() -> None:
    result = figures(stock_fundamentals(income_years=income_years()[1:]))

    assert result.growth.revenue_1y == 0.1364
    assert result.growth.revenue_3y is None
    assert reasons(result)["growth.revenue_3y"] == "too few fiscal years"

    first, second, _, last = income_years()
    gap = stock_fundamentals(income_years=(first, second, last), cash_flow_years=())
    missing = reasons(figures(gap))
    for field in ("revenue_1y", "revenue_3y", "net_income_1y", "net_income_3y"):
        assert missing[f"growth.{field}"] == "too few fiscal years"


def test_an_empty_fifth_year_isnt_a_year() -> None:
    empty = date(2021, 12, 31)
    data = stock_fundamentals(
        income_years=(
            IncomeStatement(ends=empty, interest_expense=5e6),
            *income_years(),
        ),
        cash_flow_years=(CashFlowStatement(ends=empty), *cash_flow_years()),
    )

    assert figures(data).years[0].ends == date(2022, 12, 31)

    full = stock_fundamentals(
        income_years=(IncomeStatement(ends=empty, revenue=1e6), *income_years())
    )
    assert [y.ends.year for y in figures(full).years] == [2022, 2023, 2024, 2025]


def test_the_trailing_period_is_used_only_when_it_holds_up() -> None:  # @AC4
    result = figures(stock_fundamentals(income_ttm=income_ttm(net_income=None)))

    assert result.income.model_dump() == {
        "basis": "fiscal_year",
        "ends": date(2025, 12, 31),
    }
    assert result.current.revenue == 1500 * MILLION
    assert result.cash_flow.model_dump() == {
        "basis": "ttm",
        "ends": date(2026, 9, 30),
    }

    old = cash_flow_ttm().model_copy(update={"ends": date(2025, 6, 30)})
    result = figures(stock_fundamentals(cash_flow_ttm=old))
    assert result.cash_flow.basis == "fiscal_year"
    assert result.current.free_cash_flow == 270 * MILLION
    assert result.income.basis == "ttm"

    same = cash_flow_ttm().model_copy(update={"ends": date(2025, 12, 31)})
    assert figures(stock_fundamentals(cash_flow_ttm=same)).cash_flow.basis == "ttm"
    none = figures(stock_fundamentals(cash_flow_ttm=None))
    assert none.cash_flow.basis == "fiscal_year"
    unfree = figures(stock_fundamentals(cash_flow_ttm=cash_flow_ttm(free=None)))
    assert unfree.cash_flow.basis == "fiscal_year"


def test_the_newest_balance_sheet_that_reports_equity_counts() -> None:  # @AC4
    assert figures().balance_sheet == date(2026, 9, 30)

    data = stock_fundamentals()
    data = data.model_copy(
        update={
            "quarterly_balance_sheets": (
                data.quarterly_balance_sheets[0],
                balance_sheet(equity=None),
            )
        }
    )
    result = figures(data)

    assert result.balance_sheet == date(2025, 12, 31)
    assert result.valuation.pb == 8.8889


def test_a_yearly_sheet_wins_over_a_quarterly_one_of_the_same_date() -> None:
    data = stock_fundamentals(
        yearly_balance_sheets=(balance_sheet(equity=800),),
    )

    assert figures(data).valuation.pb == 10.0


def test_the_example_has_no_signs() -> None:  # @AC5
    result = figures()

    assert result.signs == []
    assert result.note is None


BANK: dict[str, Any] = {"industry": "banks-diversified"}


def with_income(**lines: list[float | None]) -> dict[str, Any]:
    return {"income_years": income_years(**lines)}


def falling_profit() -> dict[str, Any]:
    return with_income(net_income=[150, 300, 280, 260])


def falling_revenue() -> dict[str, Any]:
    return with_income(revenue=[1000, 1500, 1400, 1300])


def operating(*amounts: float | None) -> dict[str, Any]:
    return {"cash_flow_years": cash_flow_years(operating=list(amounts))}


def debt(total: float, ebitda: float | None = 500) -> dict[str, Any]:
    return {"total_debt": total * MILLION, "income_ttm": income_ttm(ebitda=ebitda)}


def interest(amount: float | None) -> dict[str, Any]:
    return with_income(interest_expense=[20, 20, 20, amount])


def equity(amount: float) -> dict[str, Any]:
    return {"quarterly_balance_sheets": (balance_sheet(equity=amount),)}


@pytest.mark.parametrize(
    ("sign", "changes", "close", "appears"),
    [
        ("falling_profit", falling_profit(), 125, True),
        ("falling_profit", with_income(net_income=[150, 300, 280, 280]), 125, False),
        ("falling_profit", with_income(net_income=[150, 200, 280, 260]), 125, False),
        ("falling_profit", with_income(net_income=[150, None, 280, 260]), 125, False),
        ("falling_revenue", falling_revenue(), 125, True),
        (
            "falling_revenue",
            with_income(revenue=[1000, 1500, 1300, 1300]),
            125,
            False,
        ),
        ("falling_revenue", falling_revenue() | BANK, 125, False),
        ("cheap_on_falling_business", falling_profit(), 59.9, True),
        ("cheap_on_falling_business", falling_revenue(), 59.9, True),
        ("cheap_on_falling_business", falling_profit(), 60, False),
        ("cheap_on_falling_business", {}, 10, False),
        ("loss", {"income_ttm": income_ttm(net_income=-1)}, 125, True),
        ("loss", {"income_ttm": income_ttm(net_income=0)}, 125, False),
        (
            "negative_free_cash_flow",
            {"cash_flow_ttm": cash_flow_ttm(free=-1)},
            125,
            True,
        ),
        (
            "negative_free_cash_flow",
            {"cash_flow_ttm": cash_flow_ttm(free=0)},
            125,
            False,
        ),
        (
            "negative_free_cash_flow",
            {"cash_flow_ttm": cash_flow_ttm(free=-1)} | BANK,
            125,
            False,
        ),
        ("profit_without_cash", operating(260, 200, 250, 339), 125, True),
        ("profit_without_cash", operating(260, 200, 250, 340), 125, False),
        (
            "profit_without_cash",
            with_income(net_income=[150, -100, -100, 100]) | operating(1, 1, 1, 1),
            125,
            False,
        ),
        ("profit_without_cash", operating(260, None, 250, 339), 125, False),
        ("profit_without_cash", operating(260, 200, 250, 339) | BANK, 125, False),
        ("high_debt", debt(2151), 125, True),
        ("high_debt", debt(200, ebitda=-50), 125, True),
        ("high_debt", debt(2150), 125, False),
        ("high_debt", debt(100, ebitda=-50), 125, False),
        ("high_debt", debt(2151) | BANK, 125, False),
        ("high_debt", debt(2151, ebitda=None), 125, False),
        ("thin_interest_cover", interest(201), 125, True),
        ("thin_interest_cover", interest(200), 125, False),
        ("thin_interest_cover", interest(None), 125, False),
        ("thin_interest_cover", interest(201) | BANK, 125, False),
        ("negative_equity", equity(0), 125, True),
        ("negative_equity", equity(1), 125, False),
    ],
)
def test_a_sign_appears_exactly_when_its_rule_holds(  # @AC5
    sign: str, changes: dict[str, Any], close: float, appears: bool
) -> None:
    result = figures(stock_fundamentals(**changes), close=close)

    assert (sign in [s.sign for s in result.signs]) is appears


def detail(sign: str, changes: dict[str, Any], close: float = 125.0) -> str:
    result = figures(stock_fundamentals(**changes), close=close)
    return next(s.detail for s in result.signs if s.sign == sign)


def test_the_details_hold_the_numbers() -> None:  # @AC5
    three = with_income(net_income=[400, 300, 280, 260])
    assert detail("falling_profit", three) == (
        "Net income fell in each of the last 3 fiscal years, from 400.0m to 260.0m EUR."
    )
    assert detail("falling_revenue", falling_revenue()) == (
        "Revenue fell in each of the last 2 fiscal years, from 1.5bn to 1.3bn EUR."
    )
    assert detail("cheap_on_falling_business", falling_profit(), 59.9) == (
        "P/E of 11.98, below 12, while net income fell."
    )
    both = with_income(
        net_income=[150, 300, 280, 260], revenue=[1000, 1500, 1400, 1300]
    )
    assert detail("cheap_on_falling_business", both, 59.9).endswith(
        "while net income and revenue fell."
    )
    assert detail("loss", {"income_ttm": income_ttm(net_income=-1)}) == (
        "Net income of -1.0m EUR."
    )
    assert detail(
        "negative_free_cash_flow", {"cash_flow_ttm": cash_flow_ttm(free=-1)}
    ) == ("Free cash flow of -1.0m EUR.")
    assert detail("profit_without_cash", operating(260, 200, 250, 339)) == (
        "Over the last 3 fiscal years, operating cash flow of 789.0m against "
        "net income of 790.0m EUR."
    )
    high = "Net debt of 2.0bn against EBITDA of 500.0m EUR, above 4 times."
    assert detail("high_debt", debt(2151)) == high
    for sector in ("utilities", "real_estate"):
        assert detail("high_debt", debt(2151) | {"sector": sector}) == (
            f"{high} High debt is usual in this sector."
        )
    assert detail("high_debt", debt(200, ebitda=-50)) == (
        "Net debt of 50.0m against EBITDA of -50.0m EUR, which isn't positive."
    )
    assert detail("thin_interest_cover", interest(201)) == (
        "EBIT covers interest 1.99 times, below 2."
    )
    assert detail("negative_equity", equity(0)) == "Equity of 0 EUR."


def test_signs_are_in_the_specs_order() -> None:
    changes = falling_profit() | {"income_ttm": income_ttm(net_income=-1)} | equity(0)

    signs = [s.sign for s in figures(stock_fundamentals(**changes)).signs]

    assert signs == ["falling_profit", "loss", "negative_equity"]


@pytest.mark.parametrize(
    ("total", "noted"),
    [(481, True), (119, True), (480, False), (120, False), (None, False)],
)
def test_a_debt_far_from_the_yearly_balance_sheet_gives_a_note(  # @AC7
    total: float | None, noted: bool
) -> None:
    total_debt = None if total is None else total * MILLION

    note = figures(stock_fundamentals(total_debt=total_debt)).note

    if noted:
        assert note == (
            f"Yahoo's summary gives a debt of {total}.0m EUR, the balance sheet "
            "of 2025-12-31 240.0m: treat the debt figures with care."
        )
    else:
        assert note is None


def test_a_property_company_gets_a_note() -> None:
    note = figures(stock_fundamentals(sector="real_estate")).note

    assert note is not None and "revaluations" in note
