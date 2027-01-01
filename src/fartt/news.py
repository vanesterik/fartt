"""
A stock's recent headlines as pure functions over the provider's `CompanyNews`:
those whose headline names the company, and a few others.

Only the headline decides, by a rule that can misjudge: what it doesn't
recognise is in `other` and counted, never hidden.

"""

import re
import unicodedata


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
