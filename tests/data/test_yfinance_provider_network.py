from datetime import UTC, date, datetime, timedelta

import pytest
import yfinance

from fartt.data import (
    MarketName,
    ScreenFilters,
    UnknownTicker,
    YFinanceProvider,
)
from fartt.data.yfinance_provider import (
    _YahooSession,  # pyright: ignore[reportPrivateUsage]
)


@pytest.mark.network
@pytest.mark.parametrize("ticker", ["AAPL", "ASML.AS"])
def test_history_returns_recent_closed_sessions(ticker: str) -> None:
    history = YFinanceProvider().history(
        ticker, datetime.now(UTC).date() - timedelta(days=30)
    )

    dates = [c.date for c in history.candles]
    assert dates
    assert dates == sorted(dates)
    assert all(c.low <= c.close <= c.high for c in history.candles)


@pytest.mark.network
def test_unknown_ticker_is_reported() -> None:
    with pytest.raises(UnknownTicker):
        YFinanceProvider().history("NOSUCHTICKERXYZ", None)


@pytest.mark.network
def test_quote_returns_a_price_and_an_aware_time() -> None:
    quote = YFinanceProvider().quote("AAPL")

    assert quote.last > 0
    assert quote.time.tzinfo is not None


@pytest.mark.network
def test_dividends_are_split_adjusted_like_the_candles() -> None:
    # NVDA split 10-for-1 on 2024-06-10; its 2023 dividends were 0.04 a share,
    # 0.004 in today's shares, as its 2023 candles are.
    history = YFinanceProvider().history("NVDA", date(2023, 1, 1))

    in_2023 = [d.amount for d in history.dividends if d.date.year == 2023]
    assert in_2023
    assert all(amount == pytest.approx(0.004) for amount in in_2023)


@pytest.mark.network
def test_fundamentals_name_the_lines_yahoo_uses() -> None:
    fundamentals = YFinanceProvider().fundamentals("ASML.AS")

    for last in (
        fundamentals.income_years[-1],
        fundamentals.cash_flow_years[-1],
        fundamentals.yearly_balance_sheets[-1],
    ):
        assert None not in last.model_dump().values(), last


@pytest.mark.network
def test_company_events_read_the_fields_yahoo_uses() -> None:
    stock = YFinanceProvider().company_events("ASML.AS")
    fund = YFinanceProvider().company_events("IWDA.AS")

    assert not stock.is_fund
    assert stock.next_earnings is not None or stock.last_earnings is not None
    assert stock.ex_dividend is not None
    assert fund.is_fund


@pytest.mark.network
def test_news_reads_the_fields_yahoo_uses() -> None:
    news = YFinanceProvider().news("ASML.AS")

    assert news.name.startswith("ASML")
    assert news.articles
    assert any(article.summary for article in news.articles)
    assert all(article.link.startswith("https://") for article in news.articles)


@pytest.mark.network
def test_press_releases_read_the_fields_yahoo_uses() -> None:
    releases = YFinanceProvider().press_releases("KPN.AS")

    assert "KPN" in releases.name
    assert releases.articles
    assert all(article.link.startswith("https://") for article in releases.articles)


@pytest.mark.network
@pytest.mark.parametrize("market", ["us", "europe"])
def test_screen_reads_the_fields_yahoo_uses(market: MarketName) -> None:
    filters = ScreenFilters({"EUR": 2e9, "NOK": 20e9, "USD": 2.5e9}, True, 4, None)

    stocks = YFinanceProvider().screen(market, filters)

    assert len(stocks) > 50
    assert {"within_limit", "over_limit", "not_judged"} <= {s.debt for s in stocks}
    complete = [
        s
        for s in stocks
        if None
        not in (
            s.price,
            s.market_cap,
            s.average_volume_3m,
            s.average_200d,
            s.return_1y,
        )
    ]
    assert len(complete) > len(stocks) / 2


@pytest.mark.network
def test_an_industry_search_finds_the_stocks_own_listing() -> None:
    provider = YFinanceProvider()
    industry = provider.fundamentals("ASML.AS").industry
    assert industry is not None

    found = provider.industry_listings("europe", [industry], {"EUR": 2e9, "NOK": 20e9})

    asml = next(x for x in found if x.ticker == "ASML.AS")
    assert None not in asml


@pytest.mark.network
def test_an_empty_news_list_is_told_from_a_failed_one() -> None:
    # Yahoo answers an unknown ticker's news as it does a stock without news.
    session = _YahooSession()

    assert yfinance.Ticker("NOSUCHTICKERXYZ", session=session).get_news() == []
    assert session.answered_no_news()
