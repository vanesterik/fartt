import pytest

from fartt.data import SUFFIX_CALENDARS
from fartt.market_regime import RegimeSummary, market_of
from tests.fakes import regime_stamp


@pytest.mark.parametrize("exchange", sorted(set(SUFFIX_CALENDARS.values())))
def test_only_the_us_calendar_is_the_us_market(exchange: str) -> None:
    # @AC1
    assert market_of(exchange) == ("us" if exchange == "XNYS" else "europe")


def test_the_summary_is_the_stamp_in_short() -> None:
    # @AC5
    assert RegimeSummary.of(regime_stamp()).model_dump(mode="json") == {
        "market": "europe",
        "state": "risk_off",
        "based_on": "2026-10-29",
        "is_current": True,
    }
