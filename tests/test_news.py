"""The headlines of a stock, as pure functions."""

import pytest

from fartt.news import names_company

ING = ("ING Groep N.V.", "INGA.AS")
TARGET = ("Target Corporation", "TGT")
BESI = ("BE Semiconductor Industries N.V.", "BESI.AS")
LOREAL = ("L'Oréal S.A.", "OR.PA")
AIR_LIQUIDE = ("L'Air Liquide S.A.", "AI.PA")
BANK_OF_AMERICA = ("Bank of America Corporation", "BAC")
AHOLD = ("Koninklijke Ahold Delhaize N.V.", "AD.AS")
LVMH = ("LVMH Moët Hennessy - Louis Vuitton, Société Européenne", "MC.PA")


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
