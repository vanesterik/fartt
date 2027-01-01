"""The headlines of a stock, as pure functions."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest

from fartt.data import Article, CompanyNews
from fartt.news import StockNews, calculate_news, is_about_company, names_company

NOW = datetime(2026, 10, 29, 21, 0, tzinfo=UTC)
ING = ("ING Groep N.V.", "INGA.AS")
TARGET = ("Target Corporation", "TGT")
BESI = ("BE Semiconductor Industries N.V.", "BESI.AS")
LOREAL = ("L'Oréal S.A.", "OR.PA")
AIR_LIQUIDE = ("L'Air Liquide S.A.", "AI.PA")
BANK_OF_AMERICA = ("Bank of America Corporation", "BAC")
AHOLD = ("Koninklijke Ahold Delhaize N.V.", "AD.AS")
LVMH = ("LVMH Moët Hennessy - Louis Vuitton, Société Européenne", "MC.PA")


def article(title: str, age: timedelta, summary: str | None = None) -> Article:
    return Article(title, summary, "Reuters", NOW - age, "https://example.com/a")


def news(
    *articles: Article, releases: Sequence[Article] | None = (), back: int = 30
) -> StockNews:
    data = CompanyNews(ING[0], list(articles))
    found = None if releases is None else CompanyNews(ING[0], list(releases))
    return calculate_news(data, found, ING[1], NOW, days=back)


def days(count: float) -> timedelta:
    return timedelta(days=count)


@pytest.mark.parametrize(
    ("headline", "company"),
    [
        ("Is ING Groep (ENXTAM:INGA) Still Reasonable?", ING),
        ("Retail sales jump 9% - ING", ING),
        ("ING’s buyback advances", ING),
        ("Nvidia Inspector Was Paid Off", ("NVIDIA Corporation", "NVDA")),
        ("Why Besi shares jumped", BESI),
        ("Dear JPMorgan Stock Fans", ("JPMorgan Chase & Co.", "JPM")),
        ("JPM vs. BAC: which bank?", ("JPMorgan Chase & Co.", "JPM")),
        ("L'Oréal Opens Talks", LOREAL),
        ("L’Oréal Opens Talks", LOREAL),
        ("L'Oreal Opens Talks", LOREAL),
        ("Price target aside, Target wins", TARGET),
        ("Is Koninklijke KPN a buy?", ("Koninklijke KPN N.V.", "KPN.AS")),
        ("Ahold cuts prices", AHOLD),
        ("A Dutch grocer (ENXTAM:AD) to watch", AHOLD),
        ("This payments stock (V) is cheap", ("Visa Inc.", "V")),
        ("Meta Hit $264,000", ("Meta Platforms, Inc.", "META")),
        ("Air Liquide builds a plant", AIR_LIQUIDE),
        ("Hermes, LVMH ratings cut", LVMH),
        ("Coca-Cola raises prices", ("The Coca-Cola Company", "KO")),
        ("Amazon cuts jobs", ("Amazon.com, Inc.", "AMZN")),
        ("Galp finds oil", ("Galp Energia, SGPS, S.A.", "GALP.LS")),
        ("3M settles", ("3M Company", "MMM")),
        ("How eBay changed", ("eBay Inc.", "EBAY")),
        ("Bank of America sees outflows", BANK_OF_AMERICA),
    ],
)
def test_a_headline_that_names_the_company(
    headline: str, company: tuple[str, str]
) -> None:  # @AC2
    assert names_company(headline, *company)


@pytest.mark.parametrize(
    ("headline", "company"),
    [
        ("Analyst raises price target", TARGET),
        ("Targeting growth", TARGET),
        ("Ing. Jansen joins the board", ING),
        ("Trading is rising", ING),
        ("Bank stocks fell", BANK_OF_AMERICA),
        ("The AI boom", AIR_LIQUIDE),
        ("Air France orders jets", AIR_LIQUIDE),
        ("Gold OR oil?", LOREAL),
        ("Plan V works", ("Visa Inc.", "V")),
        ("S&P 500 slips", ("S&P Global Inc.", "SPGI")),
        ("Arnault Family Proposes Tender Offer for Christian Dior", LVMH),
        ("3 Semiconductor Stocks To Watch", BESI),
    ],
)
def test_a_headline_that_doesnt_name_the_company(
    headline: str, company: tuple[str, str]
) -> None:  # @AC2
    assert not names_company(headline, *company)


@pytest.mark.parametrize("name", ["Groupe", "The", "INGA.AS"])
def test_a_name_of_only_such_words_is_kept(name: str) -> None:
    assert names_company(f"{name} reports", name, "XX.PA")


def test_the_groups_are_newest_first() -> None:  # @AC1 @AC2
    result = news(
        article("Banks rise", days(3)),
        article("ING sells a unit", days(4)),
        article("ING buys a unit", days(1), summary="A short one."),
        article("Rates fall", days(2)),
        article("An older one", days(31)),
    )

    assert [item.title for item in result.about_company] == [
        "ING buys a unit",
        "ING sells a unit",
    ]
    assert [item.title for item in result.other] == ["Rates fall", "Banks rise"]
    assert result.about_company[0].model_dump(mode="json") == {
        "title": "ING buys a unit",
        "summary": "A short one.",
        "source": "Reuters",
        "published": "2026-10-28T21:00:00Z",
        "link": "https://example.com/a",
        "is_new": True,
    }
    assert result.window.model_dump(mode="json") == {
        "start": "2026-09-29T21:00:00Z",
        "end": "2026-10-29T21:00:00Z",
        "covers_from": "2026-09-29T21:00:00Z",
        "releases_cover_from": "2026-09-29T21:00:00Z",
        "new_since": "2026-10-28T16:30:00Z",
    }
    assert (result.left_out.about_company, result.left_out.other) == (0, 0)
    assert result.note is None


def test_what_isnt_listed_is_counted() -> None:  # @AC3
    named = [article(f"ING item {n}", days(n)) for n in range(1, 19)]
    rest = [article(f"Item {n}", days(n)) for n in range(1, 8)]

    result = news(*named, *rest)

    assert [i.title for i in result.about_company] == [
        f"ING item {n}" for n in range(1, 16)
    ]
    assert [i.title for i in result.other] == [f"Item {n}" for n in range(1, 6)]
    assert (result.left_out.about_company, result.left_out.other) == (3, 2)


def test_the_same_headline_is_shown_once_the_newest() -> None:  # @AC3
    result = news(
        article("ING rises", days(5)),
        article("ING rises", days(2)),
        article("ING rises", days(-1)),  # Not public yet
    )

    assert [i.published for i in result.about_company] == [NOW - days(2)]
    assert result.left_out.about_company == 0


def test_only_the_30_days_up_to_now_count() -> None:  # @AC4
    second = timedelta(seconds=1)

    result = news(
        article("ING in a second", -second),
        article("ING now", timedelta()),
        article("ING at the start", days(30)),
        article("ING before it", days(30) + second),
    )

    assert [i.title for i in result.about_company] == ["ING now", "ING at the start"]
    assert result.left_out.about_company == 0


@pytest.mark.parametrize(
    ("articles", "older"),
    [
        ([], ""),
        ([article("ING tomorrow", days(-1))], ""),
        (
            [article("ING long ago", days(90)), article("ING before", days(40))],
            " Its newest older item is from 2026-09-19.",
        ),
    ],
)
def test_no_news_in_the_window(articles: list[Article], older: str) -> None:  # @AC5
    result = news(*articles)

    assert (result.about_company, result.other) == ([], [])
    assert result.window.covers_from == result.window.start
    assert result.note == (
        f"Yahoo has no news for this stock in the last 30 days.{older} That "
        "doesn't mean nothing happened."
    )


def test_a_note_when_no_headline_names_the_company() -> None:  # @AC6
    result = news(article("Banks rise", days(3)), article("Old", days(31)))

    assert result.note == (
        "No headline names the company, so the items may not be about it."
    )


def test_a_list_that_doesnt_reach_back_30_days_says_so() -> None:  # @AC7
    result = news(article("ING rises", days(1)), article("Banks rise", days(2)))

    assert result.window.covers_from == NOW - days(2)
    assert result.note == (
        "Yahoo's list goes back only to 2026-10-27 21:00 UTC, so earlier news may "
        "be missing."
    )


def test_both_notes_together() -> None:  # @AC6 @AC7
    note = news(article("Banks rise", days(2))).note

    assert note is not None
    assert note.startswith("No headline names the company")
    assert "goes back only to 2026-10-27" in note


def test_a_long_summary_is_cut_at_a_word() -> None:  # @AC1
    result = news(article("ING rises", days(1), summary="word " * 100))

    summary = result.about_company[0].summary
    assert summary is not None
    assert len(summary) <= 200
    assert summary.endswith("word...")


def test_the_longest_items_still_fit() -> None:  # @AC3
    def long(title: str, age: int) -> Article:
        return Article(
            f"{title} {age} " + "é" * 180,
            "word " * 60,
            "A publisher",
            NOW - days(age),
            "https://example.com/" + "a" * 260,
        )

    result = news(
        *(long("ING", n) for n in range(1, 16)), *(long("Item", n) for n in range(1, 6))
    )

    shown = len(result.about_company) + len(result.other)
    left = result.left_out.about_company + result.left_out.other
    assert 0 < shown < 20
    assert shown + left == 20
    # The others go first.
    assert result.other == []


def test_days_sets_how_far_back_it_looks() -> None:  # @AC1
    second = timedelta(seconds=1)
    rest = [article(f"Item {n}", timedelta(hours=n)) for n in range(1, 8)]

    result = news(
        article("ING now", timedelta()),
        article("ING at the start", days(7)),
        article("ING before it", days(7) + second),
        *rest,
        back=7,
    )

    assert [i.title for i in result.about_company] == ["ING now", "ING at the start"]
    assert result.window.start == NOW - days(7)
    assert result.window.covers_from == NOW - days(7)
    assert (result.left_out.about_company, result.left_out.other) == (0, 2)
    assert result.note is None


@pytest.mark.parametrize(("back", "period"), [(7, "7 days"), (1, "day")])
def test_the_note_names_the_days_looked_at(back: int, period: str) -> None:  # @AC1
    result = news(article("ING before", days(10)), back=back)

    assert result.note == (
        f"Yahoo has no news for this stock in the last {period}. Its newest older "
        "item is from 2026-10-19. That doesn't mean nothing happened."
    )


def test_a_list_that_doesnt_reach_back_7_days_says_so() -> None:  # @AC1
    result = news(article("ING rises", days(2)), back=7)

    assert result.window.covers_from == NOW - days(2)
    assert result.note is not None
    assert "goes back only to 2026-10-27 21:00 UTC" in result.note


@pytest.mark.parametrize(
    ("ticker", "now", "since"),
    [
        # Thursday evening: Wednesday's close.
        ("INGA.AS", (2026, 10, 29, 21, 0), (2026, 10, 28, 16, 30)),
        # Thursday, before the close: Wednesday closed last, so Tuesday's.
        ("INGA.AS", (2026, 10, 29, 16, 0), (2026, 10, 27, 16, 30)),
        # Monday evening: Friday's close, each exchange its own.
        ("INGA.AS", (2026, 10, 26, 21, 0), (2026, 10, 23, 15, 30)),
        ("JPM", (2026, 10, 26, 21, 0), (2026, 10, 23, 20, 0)),
        # Saturday: Friday closed last, so Thursday's.
        ("INGA.AS", (2026, 10, 31, 12, 0), (2026, 10, 29, 16, 30)),
        # The day after Thanksgiving, and the Monday after that short day.
        ("JPM", (2026, 11, 27, 21, 0), (2026, 11, 25, 21, 0)),
        ("JPM", (2026, 11, 30, 22, 0), (2026, 11, 27, 18, 0)),
    ],
)
def test_news_is_new_since_the_close_before_the_newest(
    ticker: str, now: tuple[int, ...], since: tuple[int, ...]
) -> None:  # @AC2
    year, month, day, hour, minute = now
    moment = datetime(year, month, day, hour, minute, tzinfo=UTC)
    year, month, day, hour, minute = since

    result = calculate_news(CompanyNews("ING Groep N.V.", []), None, ticker, moment)

    assert result.window.new_since == datetime(
        year, month, day, hour, minute, tzinfo=UTC
    )


def test_each_item_says_whether_it_is_new() -> None:  # @AC2
    since = NOW - datetime(2026, 10, 28, 16, 30, tzinfo=UTC)
    second = timedelta(seconds=1)

    result = news(
        article("ING after the close", since - second),
        article("ING at the close", since),
        article("Banks rise", timedelta(hours=1)),
        article("Rates fall", days(3)),
    )

    assert [i.is_new for i in result.about_company] == [True, False]
    assert [i.is_new for i in result.other] == [True, False]


START_OF_TEXT = "Progress on share buyback programme Amsterdam, 27 October 2026 ING "


@pytest.mark.parametrize(
    ("headline", "text", "about"),
    [
        ("ING appoints a new CFO", None, True),
        ("Progress on share buyback programme", START_OF_TEXT + "bought", True),
        ("A partner wins a contract from ING", "A partner said", True),
        ("Sanoma signs a credit facility", "Sanoma signed with six banks", False),
        ("A credit facility", None, False),
        # Only the first 160 characters count, in whole words.
        ("A credit facility", "x" * 156 + " ING arranged it", True),
        ("A credit facility", "x" * 157 + " ING arranged it", False),
        ("A credit facility", "x" * 156 + " INGENIOUS arranged it", False),
        ("A credit facility", "ING" + "x" * 200, False),
    ],
)
def test_a_release_about_the_company(
    headline: str, text: str | None, about: bool
) -> None:  # @AC2
    assert is_about_company(article(headline, days(1), text), *ING) is about


@pytest.mark.parametrize(
    "words",
    [
        "Market Size, Share",
        "Market Forecast to Grow",
        "Market Report 2026",
        "Market to Reach USD 5 Billion",
        "MARKET TO GROW",
        "Market - Global Forecast 2026-2032",
        "Global Strategic Business Report",
        "Profiling ING and others",
        "Featuring Analysis of ING",
    ],
)
def test_a_market_research_advert_isnt_about_the_company(words: str) -> None:  # @AC3
    advert = article(f"Payments {words}: ING", days(1), "ING leads the market")

    assert not is_about_company(advert, *ING)


OLD = article("Another company's old release", days(31))


def test_the_releases_are_a_list_of_their_own() -> None:  # @AC1 @AC4
    result = news(
        article("ING rises", days(2)),
        article("ING before", days(31)),
        releases=[
            *(article(f"ING release {n}", days(n)) for n in (3, 7, 1, 5, 2, 6, 4)),
            article("Sanoma signs", days(1)),
            article("Payments Market Size: ING", days(1)),
            OLD,
        ],
    )

    assert result.press_releases is not None
    assert [i.title for i in result.press_releases] == [
        f"ING release {n}" for n in range(1, 6)
    ]
    assert [i.is_new for i in result.press_releases] == [True] + [False] * 4
    assert [i.title for i in result.about_company] == ["ING rises"]
    assert result.left_out.press_releases == 2
    assert result.left_out.unrelated_releases == 2
    assert result.warning is None
    assert result.note is None


def test_releases_keep_to_the_window_and_one_per_headline() -> None:  # @AC5
    buyback = "Progress on share buyback programme"
    second = timedelta(seconds=1)

    result = news(
        releases=[
            article("ING tomorrow", -second),
            article(buyback, timedelta(hours=1), "Another company bought shares"),
            article(buyback, days(1), "ING bought shares"),
            article(buyback, days(6), "ING bought shares"),
            article("ING at the start", days(7)),
            article("ING before it", days(7) + second),
        ],
        back=7,
    )

    assert result.press_releases is not None
    assert [(i.title, i.published) for i in result.press_releases] == [
        (buyback, NOW - days(1)),
        ("ING at the start", NOW - days(7)),
    ]
    assert result.left_out.press_releases == 0
    assert result.left_out.unrelated_releases == 1


def test_a_headline_in_both_lists_is_shown_as_a_release() -> None:  # @AC1 @AC5
    result = news(
        article("ING buys a unit", days(1)),
        article("ING item", days(1)),
        article("ING release 6", days(6)),
        article("Sanoma signs", days(2)),
        releases=[
            article("ING buys a unit", days(1)),
            *(article(f"ING release {n}", days(n)) for n in range(2, 7)),
            article("Sanoma signs", days(2)),
        ],
    )

    assert result.press_releases is not None
    assert result.press_releases[0].title == "ING buys a unit"
    # One that isn't listed as a release stays a headline.
    assert [i.title for i in result.about_company] == ["ING item", "ING release 6"]
    assert [i.title for i in result.other] == ["Sanoma signs"]


def test_releases_that_couldnt_be_read() -> None:  # @AC6
    result = news(
        article("ING rises", days(1)), article("Old", days(31)), releases=None
    )

    assert [i.title for i in result.about_company] == ["ING rises"]
    assert result.press_releases is None
    assert result.window.releases_cover_from is None
    assert result.left_out.press_releases is None
    assert result.left_out.unrelated_releases is None
    assert result.warning == (
        "The press releases couldn't be read, so what the company itself announced "
        "may be missing. The headlines are complete without them."
    )
    assert result.note is None


def test_no_releases_about_the_company() -> None:  # @AC6
    result = news(
        article("ING rises", days(1)),
        article("Old", days(31)),
        releases=[article("Sanoma signs", days(1)), OLD],
    )

    assert result.press_releases == []
    assert result.warning is None
    assert result.note is None


@pytest.mark.parametrize(
    ("releases", "note"),
    [
        (
            [article("ING buys a unit", days(1)), OLD],
            (
                "There are no headlines for this stock in the last 30 days besides the "
                "press releases in press_releases."
            ),
        ),
        (
            [article("Sanoma signs", days(1)), OLD],
            (
                "Yahoo has no news for this stock in the last 30 days. That doesn't "
                "mean nothing happened."
            ),
        ),
        (
            None,
            (
                "Yahoo has no headlines for this stock in the last 30 days. That "
                "doesn't mean nothing happened."
            ),
        ),
    ],
)
def test_the_note_without_headlines(
    releases: list[Article] | None, note: str
) -> None:  # @AC6 @AC7
    assert news(releases=releases).note == note


def test_the_note_points_to_the_releases_when_no_headline_names_it() -> None:
    # @AC7
    result = news(
        article("Banks rise", days(3)),
        article("Old", days(31)),
        releases=[article("ING buys a unit", days(1)), OLD],
    )

    assert result.note == (
        "No headline names the company, so the items may not be about it. The "
        "releases in press_releases are."
    )


def test_a_release_list_that_doesnt_reach_back_says_so() -> None:  # @AC5
    result = news(
        article("ING rises", days(1)),
        article("Old", days(31)),
        releases=[article("Sanoma signs", days(2))],
    )

    assert result.window.covers_from == NOW - days(30)
    assert result.window.releases_cover_from == NOW - days(2)
    assert result.note == (
        "Yahoo's list of press releases goes back only to 2026-10-27 21:00 UTC, so "
        "earlier ones may be missing."
    )


def test_the_longest_releases_are_dropped_and_counted() -> None:  # @AC4
    result = news(
        *(article(f"ING item {n}", days(n)) for n in range(1, 16)),
        releases=[
            article(f"ING {n} " + "é" * 180, days(n), "word " * 60) for n in range(1, 6)
        ],
    )

    assert result.press_releases is not None
    assert 0 < len(result.press_releases) < 5
    assert result.left_out.press_releases == 5 - len(result.press_releases)
    # They take nothing from the headlines.
    assert len(result.about_company) == 15
