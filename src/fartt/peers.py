"""
The companies a stock's valuation is compared with, as pure functions over what
the provider's industry search found: which listings are peers, and per ratio
the medians and counts beside the stock's own.

An industry is a rough match, so the peers are named for the reader to judge,
and the comparison states figures and positions, never a verdict.

"""

from collections.abc import Mapping, Sequence
from statistics import median
from typing import Literal, NamedTuple, get_args

from pydantic import BaseModel, Field

from fartt.data import IndustryListing, MarketName
from fartt.fundamentals import NOT_REPORTED, RATIO_DECIMALS, MissingFigure
from fartt.screen import listing_preference

MAX_PEERS = 8
MIN_MARKET_VALUE = 2_000_000_000  # EUR
MIN_WITH_RATIO = 3  # Peers a median needs

RatioName = Literal["pe", "pb", "ev_to_ebitda"]
RATIOS: tuple[RatioName, ...] = get_args(RatioName)

# Yahoo's two kinds of bank count as one industry.
_BANKS = ("banks-diversified", "banks-regional")


class PeerCompany(NamedTuple):
    ticker: str
    name: str
    market: MarketName
    market_value: int  # EUR


class Ratios(BaseModel):
    pe: float | None = Field(description="Market value over net income")
    pb: float | None = Field(description="Market value over equity")
    ev_to_ebitda: float | None = Field(description="Enterprise value over EBITDA")


class Peer(Ratios):
    ticker: str = Field(description="The listing, in Yahoo's format")
    name: str = Field(description="The company's name")
    market: MarketName = Field(description="The market of the listing")
    market_value: int = Field(description="The market value, in EUR")
    is_current: bool = Field(description="False when its data is stale or missing")
    note: str | None = Field(description="Why a ratio is null, or how old it is")


class PeerGroup(BaseModel):
    median: float | None = Field(
        description=f"The median, null with fewer than {MIN_WITH_RATIO} peers"
    )
    peers: int = Field(description="How many peers have the ratio")
    lower: int | None = Field(
        description=(
            "How many of them have a lower ratio than the stock, null when the "
            "stock's is null"
        )
    )


class RatioAgainstPeers(BaseModel):
    stock: float | None = Field(description="The stock's ratio")
    all: PeerGroup = Field(description="Over all peers")
    own_market: PeerGroup = Field(description="Over the peers in the stock's market")


class AgainstPeers(BaseModel):
    pe: RatioAgainstPeers
    pb: RatioAgainstPeers
    ev_to_ebitda: RatioAgainstPeers


def industries_of(industry: str) -> tuple[str, ...]:
    """The industries whose companies can be peers of one in `industry`."""
    return _BANKS if industry in _BANKS else (industry,)


def choose_peers(
    ticker: str,
    name: str,
    market: MarketName,
    market_value: float,  # EUR, above 0
    found: Mapping[MarketName, Sequence[IndustryListing]],
    rates: Mapping[str, float],  # Units of each currency per euro, EUR at 1.0
) -> list[PeerCompany]:
    """
    At most `MAX_PEERS` companies worth at least `MIN_MARKET_VALUE`, one listing
    each: the stock's own market first, closest in size first within each.

    """
    rows: list[tuple[MarketName, IndustryListing]] = [
        (where, row) for where, listings in found.items() for row in listings
    ]
    # Read before anything is left out: the search may call a renamed company
    # by another name than the stock's cached one.
    own = {name} | {row.name for _, row in rows if row.ticker == ticker and row.name}
    companies: dict[tuple[str, str], list[tuple[MarketName, IndustryListing, float]]]
    companies = {}
    for where, row in rows:
        if row.ticker == ticker or row.name in own:
            continue
        if row.market_cap is None or row.currency is None or row.currency not in rates:
            continue
        value = row.market_cap / rates[row.currency]
        if value < MIN_MARKET_VALUE:
            continue
        key = ("name", row.name) if row.name else ("ticker", row.ticker)
        companies.setdefault(key, []).append((where, row, value))

    def preference(
        listing: tuple[MarketName, IndustryListing, float],
    ) -> tuple[bool, float, str]:
        _, row, _ = listing
        currency = row.currency or ""  # Only listings with a rate get here
        traded = (row.price or 0) * (row.average_volume_3m or 0)
        return listing_preference(currency, traded / rates[currency], row.ticker)

    peers: list[PeerCompany] = []
    for listings in companies.values():
        home = [x for x in listings if x[0] == market]
        where, row, value = min(home or listings, key=preference)
        peers.append(
            PeerCompany(row.ticker, row.name or row.ticker, where, round(value))
        )

    def closeness(peer: PeerCompany) -> tuple[bool, float, str]:
        ratio = max(peer.market_value / market_value, market_value / peer.market_value)
        return (peer.market != market, ratio, peer.ticker)

    return sorted(peers, key=closeness)[:MAX_PEERS]


def compare_with_peers(
    stock: Ratios,
    reasons: Mapping[RatioName, str],  # Why each null ratio of the stock is null
    peers: Sequence[Peer],
    market: MarketName,
) -> tuple[AgainstPeers, list[MissingFigure]]:
    """
    Each ratio of the stock beside all peers and those in its own `market`, and
    what's null with why.

    """
    groups = {"all": peers, "own_market": [p for p in peers if p.market == market]}
    blocks: dict[str, RatioAgainstPeers] = {}
    missing: list[tuple[RatioName, str, str]] = []  # Ratio, part, reason
    for ratio in RATIOS:
        value: float | None = getattr(stock, ratio)
        if value is None:
            missing.append((ratio, "stock", reasons.get(ratio, NOT_REPORTED)))
        compared: dict[str, PeerGroup] = {}
        for group, members in groups.items():
            have: list[float] = [
                x for p in members if (x := getattr(p, ratio)) is not None
            ]
            enough = len(have) >= MIN_WITH_RATIO
            compared[group] = PeerGroup(
                median=round(median(have), RATIO_DECIMALS) if enough else None,
                peers=len(have),
                lower=None if value is None else sum(x < value for x in have),
            )
            if not enough:
                counted = "1 peer has" if len(have) == 1 else f"{len(have)} peers have"
                reason = f"{counted} it; at least {MIN_WITH_RATIO} are needed"
                missing.append((ratio, f"{group}.median", reason))
        blocks[ratio] = RatioAgainstPeers(stock=value, **compared)
    return AgainstPeers(**blocks), _missing_figures(missing)


def _missing_figures(
    missing: Sequence[tuple[RatioName, str, str]],
) -> list[MissingFigure]:
    # A median missing for every ratio for the same reason is named once, which
    # keeps the answer short.
    shared: dict[tuple[str, str], int] = {}
    for _, part, reason in missing:
        if part != "stock":
            shared[part, reason] = shared.get((part, reason), 0) + 1
    merged = [key for key, count in shared.items() if count == len(RATIOS)]
    return [
        MissingFigure(field=f"against_peers.{ratio}.{part}", reason=reason)
        for ratio, part, reason in missing
        if (part, reason) not in merged
    ] + [
        MissingFigure(field=f"against_peers.*.{part}", reason=reason)
        for part, reason in merged
    ]
