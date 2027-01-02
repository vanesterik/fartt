import csv
import fcntl
import json
import os
from collections import deque
from collections.abc import Callable, Collection, Generator, Iterable
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict

from fartt.data import (
    Candle,
    DataProvider,
    Dividend,
    Fundamentals,
    History,
    Listing,
    ProviderUnavailable,
    Split,
    calendar_for,
    newest_closed_session,
    normalise_ticker,
    publishing_since,
    sessions_in_range,
)

CANDLE_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
EVENT_COLUMNS = ["Date", "Type", "Value"]
DIVIDEND = "dividend"
SPLIT = "split"


class UpdateResult(NamedTuple):
    new_candles: int  # Candles written by this update
    rebuilt: str | None  # Why the whole history was rewritten, if it was
    fetched: bool  # Whether the provider was asked at all


# Raise it when the provider reads more lines, so what was cached before is
# fetched again.
STATEMENTS_VERSION = 2


class CachedFundamentals(BaseModel):
    """A ticker's statements as the provider last gave them."""

    model_config = ConfigDict(frozen=True)

    fetched_at: datetime  # UTC, whole seconds
    fundamentals: Fundamentals
    version: int = 1  # A file without one is from before versions


class NoHistory(Exception):
    """
    The provider lists the ticker but returned no closed daily session for
    it, so there's nothing to cache. Carries the listing it fetched, which
    the cache doesn't store.

    """

    def __init__(self, listing: Listing) -> None:
        super().__init__(f"The provider has no daily history for {listing.ticker}")
        self.listing = listing


def _now() -> datetime:
    return datetime.now(UTC)


class StockCache:
    """
    Each ticker's split-adjusted daily candles, dividends, splits and
    listing, cached under `assets_dir/stocks/<TICKER>/` and kept up to date
    through a `DataProvider`:

    - `candles.csv`: `Date,Open,High,Low,Close,Volume`, ascending
    - `events.csv`: `Date,Type,Value`, `Type` being `dividend` or `split`
    - `listing.json`: the ticker's `Listing`
    - `fundamentals.json`: its `CachedFundamentals`

    Updates hold an exclusive lock on the directory's sidecar `.lock` file
    and reads a shared one, so readers never see a half-written file.
    `clock` returns the current time (UTC) and decides which sessions have
    closed.

    """

    def __init__(
        self,
        provider: DataProvider,
        assets_dir: Path,
        clock: Callable[[], datetime] = _now,
    ) -> None:
        self.provider = provider
        self._root = assets_dir / "stocks"
        self.clock = clock
        self._unrebuilt: set[str] = set()  # Their last rebuild got no candles

    def directory(self, ticker: str) -> Path:
        # calendar_for normalises the ticker and rejects any that names no
        # exchange in the universe (such as ".."), so no path escapes.
        calendar_for(ticker)
        return self._root / normalise_ticker(ticker)

    def newest_closed_session(self, ticker: str) -> date:
        return newest_closed_session(calendar_for(ticker), self.clock())

    def awaits_rebuild(self, ticker: str) -> bool:
        """
        Whether the provider's last answer to a rebuild of the ticker was a
        history without candles. What's cached is contradicted then, so it
        isn't current, whatever its last session, until an update succeeds.

        """
        return normalise_ticker(ticker) in self._unrebuilt

    def update(self, ticker: str) -> UpdateResult:
        """
        Bring the ticker's cache up to date with the provider. A ticker the
        cache hasn't seen is fetched in full. Provider errors propagate, and
        leave the cached files as they were. Later updates ask from
        `PUBLISH_SESSIONS` sessions before the last cached one and add every
        session the cache misses; while one of those is missing the provider
        is asked even when the newest session is cached. A fill without cached
        candles that gets none raises `NoHistory` and writes nothing. A rebuild
        that gets none raises `ProviderUnavailable` and writes nothing, so the
        next update tries it again.

        """
        ticker = normalise_ticker(ticker)
        calendar_for(ticker)  # an unsupported exchange fails before any I/O
        fetched = None
        if not self.directory(ticker).exists():
            # A first fill fetches before it creates the directory, so a
            # provider error or an empty history leaves no folder behind,
            # and nothing is ever removed from under another update.
            fetched = self._fetch_all(ticker)
        with self._lock(ticker, fcntl.LOCK_EX) as directory:
            candles_path = directory / "candles.csv"
            _heal_tail(candles_path)
            cached = _read_candles(candles_path)
            if not cached:
                listing, history = fetched or self._fetch_all(ticker)
                self._write_all(ticker, listing, history)
                return UpdateResult(len(history.candles), None, True)
            if (
                not (directory / "events.csv").exists()
                or not (directory / "listing.json").exists()
            ):
                return self._rebuild(ticker, reason="cache files incomplete")
            if (directory / REBUILDING).exists():
                return self._rebuild(ticker, reason="rebuild interrupted")
            last = cached[-1]
            exchange = calendar_for(ticker)
            since = publishing_since(exchange, last.date)
            if last.date >= self.newest_closed_session(ticker) and not _gap(
                exchange, cached, since
            ):
                self._unrebuilt.discard(ticker)
                return UpdateResult(0, None, False)

            history = self.provider.history(ticker, since)
            held = _cached_split_dates(directory / "events.csv")
            reason = _rebuild_reason(last, history, held)
            if reason is not None:
                # Splits the cached candles should show already and don't.
                late = any(
                    s.date <= last.date and s.date not in held for s in history.splits
                )
                return self._rebuild(ticker, reason, late)
            if not history.candles:
                # The window holds the last cached candle, so an answer
                # without any is no answer.
                raise ProviderUnavailable(f"No candles for {ticker} since {since}")

            # Events first, candles last: the last candle marks how far
            # the cache is committed, so an interrupted update is redone.
            events_path = directory / "events.csv"
            _replace(events_path, EVENT_COLUMNS, _merged_events(events_path, history))
            known = {c.date for c in cached}
            new = [c for c in history.candles if c.date not in known]
            if new:
                merged = sorted([*cached, *new], key=lambda c: c.date)
                _replace(candles_path, CANDLE_COLUMNS, map(_candle_row, merged))
            self._unrebuilt.discard(ticker)
            return UpdateResult(len(new), None, True)

    def latest(self, ticker: str, count: int) -> list[Candle]:
        """Up to `count` of the newest cached candles, oldest first."""
        with self._read_lock(ticker) as directory:
            path = directory / "candles.csv"
            if not path.exists():
                return []
            with path.open(newline="", encoding="utf-8") as file:
                rows = deque(csv.DictReader(file), maxlen=count)
        return [_candle(row) for row in rows]

    def events(self, ticker: str) -> tuple[list[Dividend], list[Split]]:
        """The ticker's cached dividends and splits, each ascending."""
        with self._read_lock(ticker) as directory:
            path = directory / "events.csv"
            if not path.exists():
                return [], []
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
        dividends = [
            Dividend(date.fromisoformat(row["Date"]), float(row["Value"]))
            for row in rows
            if row["Type"] == DIVIDEND
        ]
        splits = [
            Split(date.fromisoformat(row["Date"]), float(row["Value"]))
            for row in rows
            if row["Type"] == SPLIT
        ]
        return dividends, splits

    def listing(self, ticker: str) -> Listing | None:
        """The ticker's cached listing, or `None` before its first update."""
        with self._read_lock(ticker) as directory:
            path = directory / "listing.json"
            if not path.exists():
                return None
            fields = json.loads(path.read_text(encoding="utf-8"))
        # A listing.json written before the first trade date was kept has
        # no such key, and reads as None.
        first_trade = fields.pop("first_trade", None)
        return Listing(
            **fields,
            first_trade=date.fromisoformat(first_trade) if first_trade else None,
        )

    def refresh_listing(self, ticker: str) -> Listing:
        """
        Ask the provider for the ticker's listing again and cache the answer,
        leaving the candles and events as they are. Provider errors
        propagate, and leave the cached listing as it was.

        """
        ticker = normalise_ticker(ticker)
        listing = self.provider.listing(ticker)
        with self._lock(ticker, fcntl.LOCK_EX) as directory:
            _write_listing(directory, listing)
        return listing

    def update_fundamentals(self, ticker: str) -> bool:
        """
        Ask the provider for the ticker's statements again once a session has
        closed since they were last fetched, or when they were cached by an
        earlier version, and say whether it was asked.
        Provider errors propagate, and leave the cached file as it was.

        """
        ticker = normalise_ticker(ticker)
        exchange = calendar_for(ticker)
        with self._lock(ticker, fcntl.LOCK_EX) as directory:
            path = directory / "fundamentals.json"
            cached = _read_fundamentals(path)
            if (
                cached is not None
                and cached.version == STATEMENTS_VERSION
                and newest_closed_session(exchange, cached.fetched_at)
                >= self.newest_closed_session(ticker)
            ):
                return False
            answer = CachedFundamentals(
                fundamentals=self.provider.fundamentals(ticker),
                fetched_at=self.clock().replace(microsecond=0),
                version=STATEMENTS_VERSION,
            )
            temporary = directory / "fundamentals.json.tmp"
            temporary.write_text(answer.model_dump_json(), encoding="utf-8")
            os.replace(temporary, path)
            return True

    def fundamentals(self, ticker: str) -> CachedFundamentals | None:
        """The ticker's cached statements, or `None` before their first fetch."""
        with self._read_lock(ticker) as directory:
            return _read_fundamentals(directory / "fundamentals.json")

    def _rebuild(self, ticker: str, reason: str, late: bool = False) -> UpdateResult:
        listing = self.provider.listing(ticker)
        history = self.provider.history(ticker, None)
        if not history.candles:
            # The cache holds candles, so an answer without any is no answer.
            self._unrebuilt.add(ticker)
            raise ProviderUnavailable(f"No candles for {ticker} in its full history")
        self._write_all(ticker, listing, history, late)
        return UpdateResult(len(history.candles), reason, True)

    def _fetch_all(self, ticker: str) -> tuple[Listing, History]:
        # The listing and full history of a ticker with no cached candles.
        listing = self.provider.listing(ticker)
        history = self.provider.history(ticker, None)
        if not history.candles:
            raise NoHistory(listing)
        return listing, history

    @contextmanager
    def _lock(self, ticker: str, operation: int) -> Generator[Path]:
        directory = self.directory(ticker)
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / ".lock", "a") as lock:
            fcntl.flock(lock, operation)
            yield directory

    @contextmanager
    def _read_lock(self, ticker: str) -> Generator[Path]:
        # Check files only once the lock is held, so a read during a first
        # fill waits for it. Without a directory no update has ever started
        # (updates create it first), so there's nothing to wait for, and a
        # read doesn't leave an empty directory behind.
        directory = self.directory(ticker)
        if not directory.exists():
            yield directory
            return
        with self._lock(ticker, fcntl.LOCK_SH):
            yield directory

    def _write_all(
        self,
        ticker: str,
        listing: Listing,
        history: History,
        late: bool = False,
    ) -> None:
        # Each file goes to a temporary sibling first and is swapped in
        # whole. Candles go last: until they are swapped in, the previous
        # last candle stands, so the next update sees the same split or
        # amendment and rebuilds again. A `late` split, dated on or before
        # that candle, would not be seen again, and the cache can be current
        # by then, so a marker stands until every file is in.
        directory = self.directory(ticker)
        if late:
            (directory / REBUILDING).touch()
        _replace(directory / "events.csv", EVENT_COLUMNS, _event_rows(history))
        _write_listing(directory, listing)
        _replace(
            directory / "candles.csv", CANDLE_COLUMNS, map(_candle_row, history.candles)
        )
        (directory / REBUILDING).unlink(missing_ok=True)
        self._unrebuilt.discard(ticker)


# In a ticker's folder while a rebuild that has to finish is being written.
REBUILDING = "rebuilding"

# Prices that differ by less than this (relatively) are the same price.
_PRICE_TOLERANCE = 1e-6


def _rebuild_reason(
    last: Candle, history: History, held: Collection[date]
) -> str | None:
    # Any change to a cached price rebuilds: a split rescales every earlier
    # candle, and small-ratio splits sit too close to real revisions for a
    # threshold to tell them apart. Volume revisions don't count.
    for split in history.splits:
        if split.date > last.date or split.date not in held:
            return (
                f"split on {split.date.isoformat()} ({split.ratio} new shares per old)"
            )
    refetched = next((c for c in history.candles if c.date == last.date), None)
    if refetched is not None and any(
        abs(new - old) > _PRICE_TOLERANCE * max(abs(old), 1e-12)
        for new, old in zip(refetched[1:5], last[1:5], strict=True)
    ):
        return "last candle amended"
    return None


def _cached_split_dates(path: Path) -> set[date]:
    # Read under the caller's lock, which `events` would wait for.
    with path.open(newline="", encoding="utf-8") as file:
        return {
            date.fromisoformat(row["Date"])
            for row in csv.DictReader(file)
            if row["Type"] == SPLIT
        }


def _write_listing(directory: Path, listing: Listing) -> None:
    temporary = directory / "listing.json.tmp"
    first_trade = listing.first_trade.isoformat() if listing.first_trade else None
    fields = listing._asdict() | {"first_trade": first_trade}
    temporary.write_text(json.dumps(fields), encoding="utf-8")
    os.replace(temporary, directory / "listing.json")


def _read_fundamentals(path: Path) -> CachedFundamentals | None:
    if not path.exists():
        return None
    return CachedFundamentals.model_validate_json(path.read_text(encoding="utf-8"))


def _heal_tail(path: Path) -> None:
    # Every line the cache writes ends in a newline, so a last line without
    # one is a write a kill cut short. It can still parse (a volume cut to
    # its first digits), so it is cut whole, and the update re-fetches it.
    if not path.exists():
        return
    content = path.read_bytes()
    if content and not content.endswith(b"\n"):
        with path.open("rb+") as file:
            file.truncate(content.rfind(b"\n") + 1)


def _read_candles(path: Path) -> list[Candle]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return [_candle(row) for row in csv.DictReader(file)]


def _gap(exchange: str, cached: list[Candle], since: date) -> bool:
    """Whether a session from `since` to the last of `cached` is missing."""
    start = max(since, cached[0].date)
    sessions = sessions_in_range(exchange, start, cached[-1].date)
    return not {c.date for c in cached}.issuperset(sessions)


def _candle(row: dict[str, str]) -> Candle:
    return Candle(
        date=date.fromisoformat(row["Date"]),
        open=float(row["Open"]),
        high=float(row["High"]),
        low=float(row["Low"]),
        close=float(row["Close"]),
        volume=float(row["Volume"]),
    )


def _candle_row(candle: Candle) -> list[str]:
    return [candle.date.isoformat(), *(str(value) for value in candle[1:])]


def _merged_events(path: Path, history: History) -> list[list[str]]:
    # The cached events and the fetched ones, one row per date and type,
    # the fetched value winning: a re-fetch never duplicates an event, and
    # an event Yahoo adds late for an already cached date isn't lost.
    rows: dict[tuple[str, str], list[str]] = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                rows[(row["Date"], row["Type"])] = [
                    row["Date"],
                    row["Type"],
                    row["Value"],
                ]
    for row in _event_rows(history):
        rows[(row[0], row[1])] = row
    return sorted(rows.values())


def _event_rows(history: History) -> list[list[str]]:
    rows = [[d.date.isoformat(), DIVIDEND, str(d.amount)] for d in history.dividends]
    rows += [[s.date.isoformat(), SPLIT, str(s.ratio)] for s in history.splits]
    return sorted(rows)


def _replace(path: Path, header: list[str], rows: Iterable[list[str]]) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(temporary, path)
