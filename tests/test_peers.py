"""Choosing a stock's peers and comparing its ratios with theirs."""

from typing import Any

import pytest

from fartt.data import IndustryListing, MarketName
from fartt.peers import (
    Peer,
    PeerCompany,
    PeerGroup,
    RatioAgainstPeers,
    RatioName,
    Ratios,
    choose_peers,
    compare_with_peers,
    industries_of,
)
from tests.fakes import industry_listing

RATES = {"EUR": 1.0, "USD": 1.25, "NOK": 10.0}


def worth(ticker: str, billions: float, **changes: Any) -> IndustryListing:
    """A listing worth `billions` of EUR."""
    listing = industry_listing(ticker, **changes)
    assert listing.currency is not None
    return listing._replace(market_cap=billions * 1e9 * RATES[listing.currency])


def chosen(
    europe: list[IndustryListing],
    us: list[IndustryListing],
    market: MarketName = "europe",
    size: float = 100e9,
) -> list[PeerCompany]:
    ticker = "ASML.AS" if market == "europe" else "ASML"
    return choose_peers(
        ticker, "ASML Holding N.V.", market, size, {"us": us, "europe": europe}, RATES
    )


def tickers(peers: list[PeerCompany]) -> list[str]:
    return [p.ticker for p in peers]


def test_the_own_market_goes_first_and_the_closest_in_size() -> None:  # @AC1
    europe = [worth("BIG.PA", 300), worth("TINY.AS", 2), worth("HALF.OL", 50)]
    us = [worth("FAR", 1000), worth("SAME", 100)]

    peers = chosen(europe, us)

    assert tickers(peers) == ["HALF.OL", "BIG.PA", "TINY.AS", "SAME", "FAR"]
    assert peers[0] == PeerCompany("HALF.OL", "HALF.OL name", "europe", 50_000_000_000)
    assert tickers(chosen(europe, us, market="us"))[:2] == ["SAME", "FAR"]


def test_at_most_eight_are_chosen() -> None:  # @AC1
    europe = [worth(f"E{i}.AS", 100 + i) for i in range(5)]
    us = [worth(f"U{i}", 100 + i) for i in range(5)]

    assert tickers(chosen(europe, us)) == [
        *(f"E{i}.AS" for i in range(5)),
        *(f"U{i}" for i in range(3)),
    ]


def test_a_peer_is_worth_two_billion_and_the_stock_may_be_smaller() -> None:  # @AC1
    europe = [worth("AT.OL", 2), worth("BELOW.AS", 1.999)]

    assert tickers(chosen(europe, [], size=0.5e9)) == ["AT.OL"]


def test_a_company_is_one_peer_by_its_listing_in_the_stocks_market() -> None:  # @AC2
    names = {"name": "Stellantis N.V."}
    europe = [
        worth("STLAP.PA", 30, average_volume_3m=5.0, **names),
        worth("STLAM.MI", 30, average_volume_3m=9.0, **names),
        worth("STL.OL", 30, average_volume_3m=99.0, **names),
    ]
    us = [worth("STLA", 30, average_volume_3m=99.0, **names)]

    assert tickers(chosen(europe, us)) == ["STLAM.MI"]
    assert tickers(chosen(europe, us, market="us")) == ["STLA"]


@pytest.mark.parametrize("name", ["ASML Holding N.V.", "ASML Renamed N.V."])
def test_the_stock_is_never_its_own_peer(name: str) -> None:  # @AC2
    europe = [worth("ASML.AS", 100, name=name), worth("ASM.AS", 30)]
    us = [worth("ASML", 100, name=name)]

    assert tickers(chosen(europe, us)) == ["ASM.AS"]


@pytest.mark.parametrize(
    "changes", [{"market_cap": None}, {"currency": None}, {"currency": "GBP"}]
)
def test_a_listing_without_a_value_in_eur_is_no_peer(changes: dict[str, Any]) -> None:
    assert chosen([], [industry_listing("BAC-PB", **changes)]) == []


def test_listings_without_a_name_stand_alone() -> None:
    europe = [worth("A.AS", 50, name=None), worth("B.AS", 40, name=None)]

    assert [(p.ticker, p.name) for p in chosen(europe, [])] == [
        ("A.AS", "A.AS"),
        ("B.AS", "B.AS"),
    ]


def test_both_kinds_of_bank_are_one_industry() -> None:  # @AC2
    banks = ("banks-diversified", "banks-regional")
    assert [industries_of(bank) for bank in banks] == [banks, banks]
    assert industries_of("semiconductors") == ("semiconductors",)


def peer(market: MarketName, pe: float | None, **changes: Any) -> Peer:
    fields: dict[str, Any] = {
        "ticker": "X", "name": "X", "market": market, "market_value": 3_000_000_000,
        "pe": pe, "pb": 2.0, "ev_to_ebitda": None, "is_current": True, "note": None,
    }  # fmt: skip
    return Peer(**(fields | changes))


STOCK = Ratios(pe=20.0, pb=2.0, ev_to_ebitda=None)
REASONS: dict[RatioName, str] = {"ev_to_ebitda": "not reported by Yahoo"}


def test_medians_and_counts_over_all_and_over_the_own_market() -> None:  # @AC4
    peers = [
        peer("europe", 10.0), peer("europe", 20.0), peer("europe", 30.5),
        peer("europe", None), peer("us", 15.0),
    ]  # fmt: skip

    against, missing = compare_with_peers(STOCK, REASONS, peers, "europe")

    assert against.pe == RatioAgainstPeers(
        stock=20.0,
        all=PeerGroup(median=17.5, peers=4, lower=2),
        own_market=PeerGroup(median=20.0, peers=3, lower=1),
    )
    assert against.pb.all == PeerGroup(median=2.0, peers=5, lower=0)
    assert against.ev_to_ebitda.all == PeerGroup(median=None, peers=0, lower=None)
    reasons = {m.field: m.reason for m in missing}
    assert reasons == {
        "against_peers.ev_to_ebitda.stock": "not reported by Yahoo",
        "against_peers.ev_to_ebitda.all.median": "0 peers have it; at least 3 are needed",
        "against_peers.ev_to_ebitda.own_market.median": (
            "0 peers have it; at least 3 are needed"
        ),
    }


def test_too_few_peers_have_one_reason_for_all_ratios() -> None:  # @AC4
    stock = Ratios(pe=20.0, pb=2.0, ev_to_ebitda=9.0)
    peers = [peer("us", 10.0, ev_to_ebitda=8.0)] * 3 + [
        peer("europe", 11.0, ev_to_ebitda=8.0)
    ]

    against, missing = compare_with_peers(stock, {}, peers, "europe")

    assert against.pe.own_market == PeerGroup(median=None, peers=1, lower=1)
    assert [(m.field, m.reason) for m in missing] == [
        ("against_peers.*.own_market.median", "1 peer has it; at least 3 are needed")
    ]
