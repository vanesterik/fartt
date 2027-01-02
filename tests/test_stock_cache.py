import json
import os
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from fartt import stock_cache
from fartt.data import (
    Candle,
    Dividend,
    History,
    Listing,
    NoStatements,
    ProviderUnavailable,
    Split,
    UnknownTicker,
    UnsupportedExchange,
    sessions_in_range,
)
from fartt.stock_cache import (
    STATEMENTS_VERSION,
    CachedFundamentals,
    NoHistory,
    StockCache,
    UpdateResult,
)
from tests.fakes import FakeProvider, stock_candle, stock_fundamentals

AAPL = Listing("AAPL", "Apple Inc.", "USD", "XNYS")
# NYSE is open at 20:00 UTC on 2026-10-29 and closed (plus margin) at 21:00.
DURING_SESSION = datetime(2026, 10, 29, 20, 0, tzinfo=UTC)
AFTER_CLOSE = datetime(2026, 10, 29, 21, 0, tzinfo=UTC)
DAYS = [date(2026, 10, 26), date(2026, 10, 27), date(2026, 10, 28), date(2026, 10, 29)]


def aapl_history() -> History:
    return History(
        [stock_candle(day, 100.0 + i) for i, day in enumerate(DAYS)],
        [Dividend(date(2026, 10, 27), 0.26)],
        [],
    )


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider({"AAPL": aapl_history()}, {"AAPL": AAPL}, now=DURING_SESSION)


@pytest.fixture
def cache(provider: FakeProvider, tmp_path: Path) -> StockCache:
    return StockCache(provider, tmp_path, clock=lambda: provider.now)


def test_first_update_writes_the_full_history(
    cache: StockCache, tmp_path: Path
) -> None:
    result = cache.update("aapl")

    assert result == UpdateResult(new_candles=3, rebuilt=None, fetched=True)
    lines = (tmp_path / "stocks" / "AAPL" / "candles.csv").read_text().splitlines()
    assert lines[0] == "Date,Open,High,Low,Close,Volume"
    assert lines[1] == "2026-10-26,99.5,101.0,99.0,100.0,1000.0"


def test_latest_returns_the_newest_candles_oldest_first(cache: StockCache) -> None:
    cache.update("AAPL")

    assert [c.date for c in cache.latest("AAPL", 2)] == DAYS[1:3]
    assert cache.latest("AAPL", 2)[-1] == stock_candle(DAYS[2], 102.0)


def test_latest_of_an_uncached_ticker_is_empty(cache: StockCache) -> None:
    assert cache.latest("AAPL", 5) == []
    assert cache.events("AAPL") == ([], [])
    assert cache.listing("AAPL") is None


def test_events_and_listing_are_cached(cache: StockCache) -> None:
    cache.update("AAPL")

    assert cache.events("AAPL") == ([Dividend(date(2026, 10, 27), 0.26)], [])
    assert cache.listing("AAPL") == AAPL


def test_the_first_trade_date_is_cached(
    cache: StockCache, provider: FakeProvider
) -> None:
    listing = AAPL._replace(first_trade=date(1980, 12, 12))
    provider.listings["AAPL"] = listing

    cache.update("AAPL")

    assert cache.listing("AAPL") == listing


def test_a_listing_cached_without_a_first_trade_date_still_reads(
    cache: StockCache, tmp_path: Path
) -> None:
    # A listing.json written before the first trade date was kept.
    cache.update("AAPL")
    (tmp_path / "stocks" / "AAPL" / "listing.json").write_text(
        json.dumps(
            {
                "ticker": "AAPL",
                "name": "Apple Inc.",
                "currency": "USD",
                "exchange": "XNYS",
            }
        )
    )

    listing = cache.listing("AAPL")

    assert listing == AAPL
    assert listing is not None and listing.first_trade is None


def test_the_sector_is_cached_with_the_listing(
    cache: StockCache, provider: FakeProvider
) -> None:
    listing = AAPL._replace(sector="technology", first_trade=date(1980, 12, 12))
    provider.listings["AAPL"] = listing

    cache.update("AAPL")

    assert cache.listing("AAPL") == listing


def test_refresh_listing_stores_the_answer_and_leaves_the_candles(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    # @AC3
    cache.update("AAPL")
    directory = tmp_path / "stocks" / "AAPL"
    (directory / "listing.json").write_text(
        json.dumps(
            {
                "ticker": "AAPL",
                "name": "Apple Inc.",
                "currency": "USD",
                "exchange": "XNYS",
            }
        )
    )
    provider.listings["AAPL"] = AAPL._replace(sector="technology")
    candles = (directory / "candles.csv").read_bytes()
    events = (directory / "events.csv").read_bytes()
    calls = list(provider.history_calls)

    before = cache.listing("AAPL")
    assert before is not None and before.sector is None
    assert cache.refresh_listing("aapl") == provider.listings["AAPL"]

    assert cache.listing("AAPL") == provider.listings["AAPL"]
    assert (directory / "candles.csv").read_bytes() == candles
    assert (directory / "events.csv").read_bytes() == events
    assert provider.history_calls == calls


def test_a_failed_refresh_leaves_the_cached_listing(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    cache.update("AAPL")
    path = tmp_path / "stocks" / "AAPL" / "listing.json"
    content = path.read_bytes()
    provider.reachable = False

    with pytest.raises(ProviderUnavailable):
        cache.refresh_listing("AAPL")

    assert path.read_bytes() == content


def test_first_update_never_writes_the_forming_session(cache: StockCache) -> None:
    cache.update("AAPL")

    assert cache.latest("AAPL", 10)[-1].date == date(2026, 10, 28)


def test_an_unreachable_provider_writes_nothing(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    provider.reachable = False

    with pytest.raises(ProviderUnavailable):
        cache.update("AAPL")
    assert not list((tmp_path / "stocks").glob("*/*.csv"))


def test_a_reader_waits_for_a_running_update(
    provider: FakeProvider, tmp_path: Path
) -> None:
    started = threading.Event()
    release = threading.Event()
    serve_history = provider.history

    def blocking_history(ticker: str, start: date | None) -> History:
        started.set()
        release.wait(timeout=5)
        return serve_history(ticker, start)

    provider.history = blocking_history  # type: ignore[method-assign]
    cache = StockCache(provider, tmp_path, clock=lambda: provider.now)
    cache.directory("AAPL").mkdir(parents=True)
    writer = threading.Thread(target=cache.update, args=("AAPL",))
    writer.start()
    assert started.wait(timeout=5)

    read: list[int] = []
    reader = threading.Thread(target=lambda: read.append(len(cache.latest("AAPL", 10))))
    reader.start()
    reader.join(timeout=0.2)
    assert reader.is_alive()  # blocked by the update's lock

    release.set()
    writer.join(timeout=5)
    reader.join(timeout=5)
    assert read == [3]


def filled(cache: StockCache, provider: FakeProvider) -> list[Candle]:
    """Fill the cache during the 10-29 session, then move past its close."""
    cache.update("AAPL")
    provider.now = AFTER_CLOSE
    return cache.latest("AAPL", 10)


def test_next_day_appends_only_the_new_session(
    cache: StockCache, provider: FakeProvider
) -> None:
    filled(cache, provider)

    assert cache.update("AAPL") == UpdateResult(1, None, True)
    assert provider.history_calls[-1] == ("AAPL", date(2026, 10, 14))
    assert [c.date for c in cache.latest("AAPL", 10)] == DAYS


def test_an_up_to_date_cache_does_not_call_the_provider(
    cache: StockCache, provider: FakeProvider
) -> None:
    cache.update("AAPL")

    assert cache.update("AAPL") == UpdateResult(0, None, False)
    assert len(provider.history_calls) == 1


def test_a_new_split_rebuilds_the_history(
    cache: StockCache, provider: FakeProvider
) -> None:
    before = filled(cache, provider)
    split = History(
        [stock_candle(c.date, c.close / 4) for c in aapl_history().candles[:3]]
        + [stock_candle(DAYS[3], 26.0)],
        [Dividend(date(2026, 10, 27), 0.065)],
        [Split(DAYS[3], 4.0)],
    )
    provider.histories["AAPL"] = split

    result = cache.update("AAPL")

    assert result == UpdateResult(
        4, "split on 2026-10-29 (4.0 new shares per old)", True
    )
    assert cache.latest("AAPL", 10)[0].close == pytest.approx(before[0].close / 4)
    assert cache.events("AAPL") == (
        [Dividend(date(2026, 10, 27), 0.065)],
        [Split(DAYS[3], 4.0)],
    )


def test_an_amended_last_candle_rebuilds_the_history(
    cache: StockCache, provider: FakeProvider
) -> None:
    filled(cache, provider)
    provider.histories["AAPL"].candles[2] = stock_candle(DAYS[2], 102.5)

    result = cache.update("AAPL")

    assert result.rebuilt == "last candle amended"
    assert cache.latest("AAPL", 2)[0].close == 102.5


def test_a_volume_only_change_is_not_an_amendment(
    cache: StockCache, provider: FakeProvider
) -> None:
    filled(cache, provider)
    provider.histories["AAPL"].candles[2] = stock_candle(DAYS[2], 102.0, volume=5.0)

    assert cache.update("AAPL") == UpdateResult(1, None, True)


def test_a_new_dividend_is_appended_and_no_price_changes(
    cache: StockCache, provider: FakeProvider
) -> None:
    before = filled(cache, provider)
    provider.histories["AAPL"].dividends.append(Dividend(DAYS[3], 0.26))

    cache.update("AAPL")

    assert cache.latest("AAPL", 10)[:-1] == before
    assert cache.events("AAPL")[0][-1] == Dividend(DAYS[3], 0.26)


def test_a_dividend_on_the_last_cached_date_is_not_recorded_twice(
    provider: FakeProvider, tmp_path: Path
) -> None:
    provider.histories["AAPL"].dividends.append(Dividend(DAYS[2], 0.1))
    cache = StockCache(provider, tmp_path, clock=lambda: provider.now)
    filled(cache, provider)

    cache.update("AAPL")  # re-fetches from 10-28, which carries the dividend

    assert cache.events("AAPL")[0].count(Dividend(DAYS[2], 0.1)) == 1


def test_a_torn_last_line_is_healed_before_updating(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    filled(cache, provider)
    with (tmp_path / "stocks" / "AAPL" / "candles.csv").open("a") as file:
        file.write("2026-10-29,10")  # a killed update's half line

    assert cache.update("AAPL") == UpdateResult(1, None, True)
    assert [c.date for c in cache.latest("AAPL", 2)] == DAYS[2:]


def test_a_last_line_missing_its_newline_is_refetched(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    filled(cache, provider)
    path = tmp_path / "stocks" / "AAPL" / "candles.csv"
    path.write_text(path.read_text().rstrip("\n"))

    assert cache.update("AAPL") == UpdateResult(2, None, True)
    assert [c.date for c in cache.latest("AAPL", 10)] == DAYS


def test_a_failed_rebuild_leaves_the_old_files(
    cache: StockCache, provider: FakeProvider
) -> None:
    before = filled(cache, provider)
    provider.histories["AAPL"].splits.append(Split(DAYS[3], 4.0))
    provider.fail_on_full_history = True

    with pytest.raises(ProviderUnavailable):
        cache.update("AAPL")
    assert cache.latest("AAPL", 10) == before


def test_an_empty_refetch_counts_as_no_answer(
    cache: StockCache, provider: FakeProvider
) -> None:
    before = filled(cache, provider)
    provider.histories["AAPL"] = History([], [], [])

    with pytest.raises(ProviderUnavailable):
        cache.update("AAPL")

    assert cache.latest("AAPL", 10) == before


def cached_files(cache: StockCache) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in cache.directory("AAPL").iterdir()}


@pytest.mark.parametrize("change", ["split", "amended", "listing missing"])
def test_a_rebuild_without_candles_keeps_the_cache_and_is_tried_again(
    cache: StockCache, provider: FakeProvider, change: str
) -> None:
    # @AC1 @AC5
    provider.histories["AAPL"].splits.append(Split(DAYS[1], 2.0))
    before = filled(cache, provider)
    events = cache.events("AAPL")
    assert events == ([Dividend(DAYS[1], 0.26)], [Split(DAYS[1], 2.0)])
    if change == "split":
        provider.histories["AAPL"].splits.append(Split(DAYS[3], 4.0))
    elif change == "amended":
        provider.histories["AAPL"].candles[2] = stock_candle(DAYS[2], 102.5)
    else:
        (cache.directory("AAPL") / "listing.json").unlink()
    files = cached_files(cache)
    provider.empty_full_history = True

    for _ in range(2):
        with pytest.raises(ProviderUnavailable, match="No candles for AAPL"):
            cache.update("AAPL")
        assert cached_files(cache) == files
        assert cache.awaits_rebuild("aapl")
    assert cache.latest("AAPL", 10) == before
    assert cache.events("AAPL") == events

    provider.empty_full_history = False

    assert cache.update("AAPL").rebuilt is not None
    assert not cache.awaits_rebuild("AAPL")
    assert cache.latest("AAPL", 10) == provider.histories["AAPL"].candles
    assert cache.events("AAPL")[1] == provider.histories["AAPL"].splits
    assert cache.update("AAPL") == UpdateResult(0, None, False)


def test_an_interrupted_split_rebuild_is_redone(
    cache: StockCache, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    filled(cache, provider)
    provider.histories["AAPL"].splits.append(Split(DAYS[3], 4.0))
    real_replace = stock_cache._replace

    def crash_on_events(path: Path, header: list[str], rows: Any) -> None:
        if path.name == "events.csv":
            raise OSError("disk full")
        real_replace(path, header, rows)

    monkeypatch.setattr(stock_cache, "_replace", crash_on_events)
    with pytest.raises(OSError):
        cache.update("AAPL")
    monkeypatch.setattr(stock_cache, "_replace", real_replace)

    assert (
        cache.update("AAPL").rebuilt == "split on 2026-10-29 (4.0 new shares per old)"
    )
    assert cache.events("AAPL")[1] == [Split(DAYS[3], 4.0)]


def test_a_missing_listing_is_restored(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    filled(cache, provider)
    cache.update("AAPL")
    (tmp_path / "stocks" / "AAPL" / "listing.json").unlink()

    cache.update("AAPL")

    assert cache.listing("AAPL") == AAPL
    assert cache.update("AAPL").fetched is False


def test_a_dividend_ahead_of_its_candle_is_recorded_once(
    cache: StockCache, provider: FakeProvider
) -> None:
    filled(cache, provider)
    # Yahoo has the 10-29 dividend but not yet the 10-29 candle.
    provider.histories["AAPL"].candles.pop()
    provider.histories["AAPL"].dividends.append(Dividend(DAYS[3], 0.26))

    for _ in range(3):
        cache.update("AAPL")

    assert cache.events("AAPL")[0].count(Dividend(DAYS[3], 0.26)) == 1


def test_a_late_dividend_on_the_last_cached_date_is_recorded(
    cache: StockCache, provider: FakeProvider
) -> None:
    filled(cache, provider)
    provider.histories["AAPL"].dividends.append(Dividend(DAYS[2], 0.1))

    cache.update("AAPL")

    assert Dividend(DAYS[2], 0.1) in cache.events("AAPL")[0]


def test_an_unterminated_last_line_is_refetched(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    filled(cache, provider)
    cache.update("AAPL")
    path = tmp_path / "stocks" / "AAPL" / "candles.csv"
    # A kill cut the volume short: the line still parses, but is wrong.
    path.write_text(path.read_text().rstrip("\n").rsplit(",", 1)[0] + ",12")

    provider.now = datetime(2026, 10, 30, 21, 0, tzinfo=UTC)
    cache.update("AAPL")

    assert cache.latest("AAPL", 1)[0].volume == 1000.0


def test_a_ticker_that_names_no_exchange_is_rejected_by_reads(
    cache: StockCache,
) -> None:
    with pytest.raises(UnsupportedExchange):
        cache.latest("..", 1)


def test_a_first_fill_without_candles_raises_no_history_and_writes_nothing(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    provider.histories["AAPL"] = History([], [], [])

    with pytest.raises(NoHistory) as raised:
        cache.update("AAPL")

    assert raised.value.listing == AAPL
    assert not (tmp_path / "stocks" / "AAPL").exists()


def test_an_unknown_ticker_leaves_no_folder(cache: StockCache, tmp_path: Path) -> None:
    with pytest.raises(UnknownTicker):
        cache.update("NOSUCH")

    assert not (tmp_path / "stocks" / "NOSUCH").exists()


def test_an_unreachable_provider_on_a_first_fill_leaves_no_folder(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    provider.reachable = False

    with pytest.raises(ProviderUnavailable):
        cache.update("AAPL")

    assert not (tmp_path / "stocks" / "AAPL").exists()


def header_only_leftover(tmp_path: Path) -> Path:
    # What a first fill without history left behind before #116.
    directory = tmp_path / "stocks" / "AAPL"
    directory.mkdir(parents=True)
    (directory / ".lock").touch()
    (directory / "candles.csv").write_text("Date,Open,High,Low,Close,Volume\n")
    (directory / "events.csv").write_text("Date,Type,Value\n")
    (directory / "listing.json").write_text(json.dumps(AAPL._asdict()))
    return directory


def test_a_header_only_leftover_is_refilled(cache: StockCache, tmp_path: Path) -> None:
    header_only_leftover(tmp_path)

    result = cache.update("AAPL")

    assert result == UpdateResult(new_candles=3, rebuilt=None, fetched=True)
    assert [c.date for c in cache.latest("AAPL", 10)] == DAYS[:3]


def test_a_header_only_leftover_without_history_raises_no_history_and_stays(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    directory = header_only_leftover(tmp_path)
    before = {path.name: path.read_text() for path in directory.iterdir()}
    provider.histories["AAPL"] = History([], [], [])

    with pytest.raises(NoHistory):
        cache.update("AAPL")

    assert {path.name: path.read_text() for path in directory.iterdir()} == before
    assert cache.latest("AAPL", 10) == []


def test_a_fill_racing_a_first_fill_updates_what_it_wrote(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    # Another server fills the cache while this one fetches: this one finds
    # the candles under the lock and updates them instead of writing its own.
    original = provider.history
    raced: list[bool] = []

    def racing_history(ticker: str, start: date | None) -> History:
        fetched = original(ticker, start)
        if not raced:
            raced.append(True)
            StockCache(provider, tmp_path, clock=lambda: provider.now).update("AAPL")
        return fetched

    provider.history = racing_history  # type: ignore[method-assign]

    result = cache.update("AAPL")

    assert result == UpdateResult(new_candles=0, rebuilt=None, fetched=False)
    assert [c.date for c in cache.latest("AAPL", 10)] == DAYS[:3]


def test_fundamentals_are_cached_with_the_time_they_were_fetched(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    provider.statements["AAPL"] = stock_fundamentals()

    assert cache.update_fundamentals("aapl") is True
    assert cache.fundamentals("AAPL") == CachedFundamentals(
        fetched_at=DURING_SESSION,
        fundamentals=stock_fundamentals(),
        version=STATEMENTS_VERSION,
    )
    assert (tmp_path / "stocks" / "AAPL" / "fundamentals.json").exists()


def test_fundamentals_are_asked_for_once_per_session(
    cache: StockCache, provider: FakeProvider
) -> None:
    provider.statements["AAPL"] = stock_fundamentals()
    cache.update_fundamentals("AAPL")

    assert cache.update_fundamentals("AAPL") is False
    provider.now = AFTER_CLOSE
    assert cache.update_fundamentals("AAPL") is True
    assert cache.update_fundamentals("AAPL") is False
    assert provider.fundamentals_calls == ["AAPL", "AAPL"]


@pytest.mark.parametrize("error", [ProviderUnavailable, NoStatements])
def test_a_failed_update_keeps_the_cached_fundamentals(
    cache: StockCache, provider: FakeProvider, error: type[Exception]
) -> None:
    provider.statements["AAPL"] = stock_fundamentals()
    cache.update_fundamentals("AAPL")
    cached = cache.fundamentals("AAPL")
    provider.now = AFTER_CLOSE
    if error is ProviderUnavailable:
        provider.reachable = False
    else:
        del provider.statements["AAPL"]

    with pytest.raises(error):
        cache.update_fundamentals("AAPL")

    assert cache.fundamentals("AAPL") == cached


def as_before_the_version(cache: StockCache) -> None:
    """Rewrite AAPL's cached statements as they were stored before #196."""
    path = cache.directory("AAPL") / "fundamentals.json"
    stored = json.loads(path.read_text())
    del stored["version"]
    path.write_text(json.dumps(stored))


def test_statements_from_an_earlier_version_are_fetched_again(
    cache: StockCache, provider: FakeProvider
) -> None:
    provider.statements["AAPL"] = stock_fundamentals()
    cache.update_fundamentals("AAPL")
    as_before_the_version(cache)

    assert cache.update_fundamentals("AAPL") is True
    assert cache.update_fundamentals("AAPL") is False


def test_statements_from_an_earlier_version_are_kept_while_unreachable(
    cache: StockCache, provider: FakeProvider
) -> None:
    provider.statements["AAPL"] = stock_fundamentals()
    cache.update_fundamentals("AAPL")
    as_before_the_version(cache)
    provider.reachable = False

    with pytest.raises(ProviderUnavailable):
        cache.update_fundamentals("AAPL")

    cached = cache.fundamentals("AAPL")
    assert cached is not None
    assert cached.fundamentals == stock_fundamentals()


def test_fundamentals_of_an_uncached_ticker_are_none(
    cache: StockCache, tmp_path: Path
) -> None:
    assert cache.fundamentals("AAPL") is None
    assert not (tmp_path / "stocks" / "AAPL").exists()


def test_a_damaged_fundamentals_file_is_a_value_error(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    directory = tmp_path / "stocks" / "AAPL"
    directory.mkdir(parents=True)
    (directory / "fundamentals.json").write_text('{"fetched_at"')

    with pytest.raises(ValueError):
        cache.fundamentals("AAPL")
    with pytest.raises(ValueError):
        cache.update_fundamentals("AAPL")


def test_updating_the_candles_leaves_the_fundamentals(
    cache: StockCache, provider: FakeProvider, tmp_path: Path
) -> None:
    provider.statements["AAPL"] = stock_fundamentals()
    cache.update_fundamentals("AAPL")
    path = tmp_path / "stocks" / "AAPL" / "fundamentals.json"
    before = path.read_text()

    cache.update("AAPL")

    assert path.read_text() == before


# 30 sessions of AAPL up to 2026-10-29, AFTER_CLOSE's session.
LONG = sessions_in_range("XNYS", date(2026, 9, 18), date(2026, 10, 29))


def long_history(*missing: date) -> History:
    """AAPL on LONG, its close rising by 1, without the `missing` sessions."""
    candles = [stock_candle(day, 100.0 + i) for i, day in enumerate(LONG)]
    return History([c for c in candles if c.date not in missing], [], [])


@pytest.mark.parametrize("back", [1, 10])
def test_a_session_published_late_is_added_to_a_current_cache(
    cache: StockCache, provider: FakeProvider, back: int
) -> None:
    # @AC1 @AC2
    late = LONG[-1 - back]
    provider.now = AFTER_CLOSE
    provider.histories["AAPL"] = long_history(late)
    cache.update("AAPL")
    assert cache.update("AAPL") == UpdateResult(0, None, True)  # Still missing

    provider.histories["AAPL"] = long_history()

    assert cache.update("AAPL") == UpdateResult(1, None, True)
    assert provider.history_calls[-1] == ("AAPL", LONG[-11])
    assert cache.latest("AAPL", 100) == long_history().candles
    assert cache.update("AAPL") == UpdateResult(0, None, False)


def test_a_late_session_and_the_next_day_are_added_together(
    cache: StockCache, provider: FakeProvider
) -> None:
    # @AC1
    provider.now = AFTER_CLOSE - timedelta(days=1)
    provider.histories["AAPL"] = long_history(LONG[-4])
    cache.update("AAPL")
    provider.now = AFTER_CLOSE
    provider.histories["AAPL"] = long_history()

    assert cache.update("AAPL") == UpdateResult(2, None, True)
    assert cache.latest("AAPL", 100) == long_history().candles


def test_a_gap_more_than_10_sessions_old_is_not_asked_for(
    cache: StockCache, provider: FakeProvider
) -> None:
    # @AC8
    provider.now = AFTER_CLOSE
    provider.histories["AAPL"] = long_history(LONG[-12])
    cache.update("AAPL")

    assert cache.update("AAPL") == UpdateResult(0, None, False)


def test_a_young_stock_has_no_gap_before_its_first_session(
    cache: StockCache, provider: FakeProvider
) -> None:
    # @AC8
    provider.now = AFTER_CLOSE
    provider.histories["AAPL"] = long_history(*LONG[:-3])
    cache.update("AAPL")

    assert cache.update("AAPL") == UpdateResult(0, None, False)


def test_a_crash_while_adding_a_late_session_leaves_the_old_file(
    cache: StockCache, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider.now = AFTER_CLOSE
    provider.histories["AAPL"] = long_history(LONG[-4])
    cache.update("AAPL")
    before = cache.latest("AAPL", 100)
    provider.histories["AAPL"] = long_history()
    swap = os.replace

    def crash_on_candles(source: Path, target: Path) -> None:
        if target.name == "candles.csv":
            raise OSError("killed")
        swap(source, target)

    monkeypatch.setattr(stock_cache.os, "replace", crash_on_candles)
    with pytest.raises(OSError):
        cache.update("AAPL")
    assert cache.latest("AAPL", 100) == before

    monkeypatch.setattr(stock_cache.os, "replace", swap)
    cache.update("AAPL")
    assert cache.latest("AAPL", 100) == long_history().candles


def test_a_split_still_rebuilds_a_cache_with_a_gap(
    cache: StockCache, provider: FakeProvider
) -> None:
    provider.now = AFTER_CLOSE - timedelta(days=1)
    provider.histories["AAPL"] = long_history(LONG[-4])
    cache.update("AAPL")
    provider.now = AFTER_CLOSE
    halved = [stock_candle(c.date, c.close / 2) for c in long_history().candles]
    provider.histories["AAPL"] = History(halved, [], [Split(LONG[-1], 2.0)])

    assert cache.update("AAPL").rebuilt is not None
    assert cache.latest("AAPL", 100) == halved


def halving_history(split_day: date, *splits: Split) -> History:
    """
    AAPL trading at half the price from `split_day`, which Yahoo hasn't
    published. With `splits` it has: the session and the split, and every
    earlier price halved.

    """
    candles = [
        stock_candle(day, 51.0 if day >= split_day or splits else 102.0)
        for day in LONG
        if splits or day != split_day
    ]
    return History(candles, [], list(splits))


def test_a_late_session_that_brings_its_split_rebuilds_the_history(
    cache: StockCache, provider: FakeProvider
) -> None:
    provider.now = AFTER_CLOSE
    provider.histories["AAPL"] = halving_history(LONG[-4])
    cache.update("AAPL")
    split = Split(LONG[-4], 2.0)
    provider.histories["AAPL"] = halving_history(LONG[-4], split)

    result = cache.update("AAPL")

    assert result.rebuilt == f"split on {LONG[-4]} (2.0 new shares per old)"
    assert cache.latest("AAPL", 100) == provider.histories["AAPL"].candles
    assert cache.events("AAPL")[1] == [split]


def test_a_split_the_cache_has_doesnt_rebuild_again(
    cache: StockCache, provider: FakeProvider
) -> None:
    provider.now = AFTER_CLOSE - timedelta(days=1)
    split = Split(LONG[-4], 2.0)
    provider.histories["AAPL"] = halving_history(LONG[-4], split)
    cache.update("AAPL")
    provider.now = AFTER_CLOSE

    assert cache.update("AAPL") == UpdateResult(1, None, True)


@pytest.mark.parametrize("file", ["events.csv", "listing.json", "candles.csv"])
def test_an_interrupted_rebuild_for_a_late_split_is_redone(
    cache: StockCache,
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
    file: str,
) -> None:
    provider.now = AFTER_CLOSE
    provider.histories["AAPL"] = halving_history(LONG[-4])
    cache.update("AAPL")
    split = Split(LONG[-4], 2.0)
    provider.histories["AAPL"] = halving_history(LONG[-4], split)
    swap = os.replace

    def crash(source: Path, target: Path) -> None:
        if target.name == file:
            raise OSError("killed")
        swap(source, target)

    monkeypatch.setattr(stock_cache.os, "replace", crash)
    with pytest.raises(OSError):
        cache.update("AAPL")
    monkeypatch.setattr(stock_cache.os, "replace", swap)

    assert cache.update("AAPL").rebuilt is not None
    assert cache.latest("AAPL", 100) == provider.histories["AAPL"].candles
    assert cache.events("AAPL")[1] == [split]


def test_an_interrupted_rebuild_survives_an_answer_without_candles(
    cache: StockCache, provider: FakeProvider
) -> None:
    # The marker of a rebuild that has to finish stands until one does.
    provider.now = AFTER_CLOSE
    provider.histories["AAPL"] = long_history()
    cache.update("AAPL")
    (cache.directory("AAPL") / stock_cache.REBUILDING).touch()
    provider.empty_full_history = True

    with pytest.raises(ProviderUnavailable):
        cache.update("AAPL")
    assert cache.latest("AAPL", 100) == long_history().candles

    provider.empty_full_history = False
    assert cache.update("AAPL").rebuilt == "rebuild interrupted"
    assert cache.update("AAPL") == UpdateResult(0, None, False)
