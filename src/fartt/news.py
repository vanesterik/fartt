"""
A stock's recent headlines as pure functions over the provider's `CompanyNews`:
those whose headline names the company, and a few others.

Only the headline decides, by a rule that can misjudge: what it doesn't
recognise is in `other` and counted, never hidden.

"""

import json
import re
import textwrap
import unicodedata
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, Field

from fartt.data import (
    Article,
    CompanyNews,
    calendar_for,
    newest_closed_session,
    session_before,
    session_close,
)

WINDOW_DAYS = 30
MAX_ABOUT_COMPANY = 15
MAX_OTHER = 5
MAX_RELEASES = 5
MAX_SUMMARY = 200
# The headlines' and the releases' share of the answer's 20,000 characters of
# JSON. Twenty usual headlines are about 10,000 and five usual releases about
# 3,000; the longest titles and links would go over.
MAX_ITEMS_CHARS = 14_500
MAX_RELEASES_CHARS = 4_000
# How much of a release's text may name the company for it to be about it.
RELEASE_START = 160

# In the headline of a market research advert, whatever the case.
_ADVERTS = (
    "market size",
    "market forecast",
    "market report",
    "market to reach",
    "market to grow",
    "global forecast",
    "business report",
    "profiling",
    "featuring analysis",
)


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Left off a company's name, compared without dots and in small letters.
_LEADING = frozenset({"the", "koninklijke"})
_TRAILING = _words(
    "inc incorporated corp corporation co company plc ltd limited llc lp nv sa sanv se "
    "spa asa as ag ab sca kgaa sgps societe anonyme europeenne "
    "group groep groupe gruppo holding holdings platforms and"
)
# First words too general to stand for a company on their own.
_GENERAL = _words(
    "advanced air allied american applied atlantic banca banco bank banque best blue "
    "british capital charles city compagnie consolidated credit data deutsche digital "
    "dollar eastern electronic energy enterprise european financial first general "
    "global great green home industrial international investment live micro morgan "
    "national new norsk north northern old one open pacific philip power prime public "
    "real regional royal smart societe south southern standard super texas trade union "
    "united universal water west western world"
)

_UNREAD_RELEASES = (
    "The press releases couldn't be read, so what the company itself announced may "
    "be missing. The headlines are complete without them."
)


class NewsItem(BaseModel):
    title: str = Field(description="The headline, as published.")
    summary: str | None = Field(
        description="The start of the article's summary, null without one."
    )
    source: str = Field(description="The publisher.")
    published: datetime = Field(description="When it was published, UTC.")
    link: str = Field(description="The article's page.")
    is_new: bool = Field(
        description="Whether it was published after the window's new_since."
    )


class NewsWindow(BaseModel):
    start: datetime = Field(description="The days asked for before end, UTC.")
    end: datetime = Field(description="The moment of the call, UTC.")
    covers_from: datetime = Field(
        description=(
            "How far back the source's list goes inside the window: start, or the "
            "oldest item when that is later."
        )
    )
    releases_cover_from: datetime | None = Field(
        description=(
            "As covers_from, for the list of press releases; null when it couldn't "
            "be read."
        )
    )
    new_since: datetime = Field(
        description=(
            "From when news is new: the close of the session before the newest "
            "closed one, on the stock's exchange, UTC."
        )
    )


class LeftOut(BaseModel):
    about_company: int = Field(description="More items that name the company.")
    other: int = Field(description="More items that don't.")
    press_releases: int | None = Field(
        description="More press releases about the company; null when unread."
    )
    unrelated_releases: int | None = Field(
        description=(
            "Press releases that aren't about the company, never listed; null when "
            "unread."
        )
    )


class StockNews(BaseModel):
    window: NewsWindow = Field(description="The period looked at.")
    about_company: list[NewsItem] = Field(
        description="The newest items whose headline names the company, newest first."
    )
    other: list[NewsItem] = Field(
        description=(
            "The newest of the rest, newest first: they may not be about the company."
        )
    )
    press_releases: list[NewsItem] | None = Field(
        description=(
            "The newest press releases about the company, newest first; empty when "
            "there were none, null when they couldn't be read."
        )
    )
    left_out: LeftOut = Field(
        description="How many more items the window holds than are listed."
    )
    warning: str | None = Field(
        description="That the press releases couldn't be read; else null."
    )
    note: str | None = Field(
        description="What to know about missing news; null when there is nothing."
    )


def calculate_news(
    data: CompanyNews,
    releases: CompanyNews | None,
    ticker: str,
    now: datetime,
    days: int = WINDOW_DAYS,
) -> StockNews:
    """
    The headlines published in the `days` days up to `now`, those that name the
    company apart from the rest, and the press releases about the company, with
    what isn't listed counted. `releases` is None when they couldn't be read.

    """
    now = now.astimezone(UTC).replace(microsecond=0)
    start = now - timedelta(days=days)
    new_since = _new_since(ticker, now)
    public = _public(data.articles, now)
    public_releases = None if releases is None else _public(releases.articles, now)

    own: list[Article] = []
    unrelated: list[Article] = []
    for found in public_releases or []:
        if found.published >= start:
            about_it = is_about_company(found, data.name, ticker)
            (own if about_it else unrelated).append(found)
    # Apart, so another company's release can't hide one with the same headline.
    own, unrelated = _without_repeats(own), _without_repeats(unrelated)
    listed = [_item(a, new_since) for a in own[:MAX_RELEASES]]
    _fit(MAX_RELEASES_CHARS, listed)

    shown = {item.title for item in listed}
    in_window = _without_repeats([a for a in public if a.published >= start])
    named: list[Article] = []
    rest: list[Article] = []
    for found in in_window:
        if found.title in shown:
            continue
        names_it = names_company(found.title, data.name, ticker)
        (named if names_it else rest).append(found)
    about = [_item(a, new_since) for a in named[:MAX_ABOUT_COMPANY]]
    other = [_item(a, new_since) for a in rest[:MAX_OTHER]]
    _fit(MAX_ITEMS_CHARS, about, other)

    covers_from = _covers_from(public, start)
    releases_from = (
        None if public_releases is None else _covers_from(public_releases, start)
    )
    unread = public_releases is None
    return StockNews(
        window=NewsWindow(
            start=start,
            end=now,
            covers_from=covers_from,
            releases_cover_from=releases_from,
            new_since=new_since,
        ),
        about_company=about,
        other=other,
        press_releases=None if unread else listed,
        left_out=LeftOut(
            about_company=len(named) - len(about),
            other=len(rest) - len(other),
            press_releases=None if unread else len(own) - len(listed),
            unrelated_releases=None if unread else len(unrelated),
        ),
        warning=_UNREAD_RELEASES if unread else None,
        note=_note(
            next((a for a in public if a.published < start), None),
            has_headlines=bool(named or rest),
            names_it=bool(named),
            has_releases=None if unread else bool(own),
            covers_from=covers_from if covers_from > start else None,
            releases_from=(
                releases_from if releases_from and releases_from > start else None
            ),
            days=days,
        ),
    )


def _public(articles: list[Article], now: datetime) -> list[Article]:
    # Newest first. Nothing after this sees an item that wasn't public yet.
    return sorted(
        (a for a in articles if a.published <= now),
        key=lambda a: a.published,
        reverse=True,
    )


def _covers_from(public: list[Article], start: datetime) -> datetime:
    oldest = public[-1].published.replace(microsecond=0) if public else start
    return max(start, oldest)


def _new_since(ticker: str, now: datetime) -> datetime:
    exchange = calendar_for(ticker)
    newest = newest_closed_session(exchange, now)
    return session_close(exchange, session_before(exchange, newest, 1))


def _without_repeats(newest_first: list[Article]) -> list[Article]:
    by_title: dict[str, Article] = {}
    for found in newest_first:
        by_title.setdefault(found.title, found)
    return list(by_title.values())


def _item(article: Article, new_since: datetime) -> NewsItem:
    summary = article.summary
    if summary is not None:
        summary = textwrap.shorten(
            summary, MAX_SUMMARY, placeholder="...", break_on_hyphens=False
        )
    return NewsItem(
        title=article.title,
        summary=summary,
        source=article.source,
        published=article.published,
        link=article.link,
        is_new=article.published > new_since,
    )


def _fit(limit: int, *lists: list[NewsItem]) -> None:
    # Drops the oldest item, those of the last list first, until they fit.
    while (
        any(lists)
        and sum(
            len(json.dumps(item.model_dump(mode="json")))
            for items in lists
            for item in items
        )
        > limit
    ):
        next(items for items in reversed(lists) if items).pop()


def _note(
    older: Article | None,
    *,
    has_headlines: bool,
    names_it: bool,
    has_releases: bool | None,
    covers_from: datetime | None,
    releases_from: datetime | None,
    days: int,
) -> str | None:
    notes: list[str] = []
    if not has_headlines:
        before = (
            f" Its newest older item is from {older.published.date().isoformat()}."
            if older
            else ""
        )
        period = "day" if days == 1 else f"{days} days"
        if has_releases:
            notes.append(
                f"There are no headlines for this stock in the last {period} "
                "besides the press releases in press_releases."
            )
        else:
            # Without the releases, only the headlines are known to be missing.
            what = "headlines" if has_releases is None else "news"
            notes.append(
                f"Yahoo has no {what} for this stock in the last {period}."
                f"{before} That doesn't mean nothing happened."
            )
    elif not names_it:
        notes.append("No headline names the company, so the items may not be about it.")
        if has_releases:
            notes.append("The releases in press_releases are.")
    if covers_from is not None:
        notes.append(
            f"Yahoo's list goes back only to {covers_from:%Y-%m-%d %H:%M} UTC, so "
            "earlier news may be missing."
        )
    if releases_from is not None:
        notes.append(
            "Yahoo's list of press releases goes back only to "
            f"{releases_from:%Y-%m-%d %H:%M} UTC, so earlier ones may be missing."
        )
    return " ".join(notes) or None


def is_about_company(release: Article, name: str, ticker: str) -> bool:
    """
    Whether a press release is about the company: its headline or the start of
    its text names it, and it isn't a market research advert.

    """
    headline = release.title.casefold()
    if any(words in headline for words in _ADVERTS):
        return False
    text = release.summary or ""
    start = text[:RELEASE_START]
    if text[RELEASE_START : RELEASE_START + 1].isalnum():
        start = start.rpartition(" ")[0]  # The last word is cut off
    return names_company(release.title, name, ticker) or names_company(
        start, name, ticker
    )


def names_company(title: str, name: str, ticker: str) -> bool:
    """
    Whether a headline names the company: by its name without legal form, by
    that name's first word, or by its ticker.

    """
    title = _plain(title)
    short = _short_name(_plain(name))
    first = short.split()[0].rstrip(",")
    names = [short]
    if first != short and _letters(first) >= 3 and first.casefold() not in _GENERAL:
        names.append(first)
    if any(_holds(title, n, exact=n.isupper() and _letters(n) <= 4) for n in names):
        return True
    symbol = ticker.partition(".")[0]
    if len(symbol) >= 3 and _holds(title, symbol, exact=len(symbol) == 3):
        return True
    return re.search(rf"(?<!\w){re.escape(symbol)}\)", title) is not None


def _plain(text: str) -> str:
    # Without accents, and with straight apostrophes.
    decomposed = unicodedata.normalize("NFD", text)
    kept = "".join(c for c in decomposed if not unicodedata.combining(c))
    return kept.replace("\u2019", "'").replace("\u2018", "'")


def _letters(text: str) -> int:
    return sum(c.isalpha() for c in text)


def _key(word: str) -> str:
    # "S.p.A." is "spa", "&" is "".
    return "".join(c for c in word if c.isalnum()).casefold()


def _short_name(name: str) -> str:
    words = name.partition(" - ")[0].split()
    while len(words) > 1 and _key(words[0]) in _LEADING:
        words = words[1:]
    while len(words) > 1 and (not _key(words[-1]) or _key(words[-1]) in _TRAILING):
        words = words[:-1]
    short = " ".join(words).rstrip(",")
    return re.sub(r"^L'(?=\w)|(?<=\w)\.com$", "", short, flags=re.IGNORECASE)


def _holds(title: str, term: str, *, exact: bool) -> bool:
    # As whole words, starting as `term` does or with anything but a small
    # letter: "price target" isn't Target, while eBay and 3M are found.
    words = r"\s+".join(re.escape(word) for word in term.split())
    pattern = re.compile(rf"(?<!\w){words}(?!\w)", 0 if exact else re.IGNORECASE)
    return any(
        found[0][0] == term[0] or not found[0][0].islower()
        for found in pattern.finditer(title)
    )
