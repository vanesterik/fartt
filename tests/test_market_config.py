import subprocess
from pathlib import Path

import pytest

from fartt.data import SECTORS
from fartt.market_config import MARKET_FILE, MarketConfigError, load_market_config

ROOT = Path(__file__).resolve().parents[1]
CHECKED_IN = ROOT / "assets" / MARKET_FILE

THRESHOLD = "high_volatility = 0.25"
US = 'us = "SPY"'
EUROPE = 'europe = "IMEU.AS"'


def changed(tmp_path: Path, *changes: tuple[str, str]) -> Path:
    """A copy of the checked-in file with each `(old, new)` replaced."""
    text = CHECKED_IN.read_text()
    for old, new in changes:
        assert old in text
        text = text.replace(old, new)
    path = tmp_path / MARKET_FILE
    path.write_text(text)
    return path


def problems(path: Path) -> str:
    with pytest.raises(MarketConfigError) as raised:
        load_market_config(path)
    return str(raised.value)


def test_the_checked_in_file_holds_the_specs_values() -> None:
    config = load_market_config(CHECKED_IN)

    assert config.source == CHECKED_IN.resolve()
    assert config.regime.high_volatility == 0.25
    assert config.regime.indices.us == "SPY"
    assert config.regime.indices.europe == "IMEU.AS"


def test_the_checked_in_file_holds_the_specs_funds() -> None:
    # @AC7
    sectors = load_market_config(CHECKED_IN).sectors

    assert sectors.us.by_sector() == {
        "technology": "XLK",
        "financials": "XLF",
        "health_care": "XLV",
        "consumer_discretionary": "XLY",
        "consumer_staples": "XLP",
        "energy": "XLE",
        "industrials": "XLI",
        "materials": "XLB",
        "utilities": "XLU",
        "real_estate": "XLRE",
        "communication_services": "XLC",
    }
    assert sectors.europe.by_sector() == {
        "technology": "STK.PA",
        "financials": "STZ.PA",
        "health_care": "STW.PA",
        "consumer_discretionary": "STR.PA",
        "consumer_staples": "STS.PA",
        "energy": "STN.PA",
        "industrials": "STQ.PA",
        "materials": "STP.PA",
        "utilities": "STU.PA",
        "real_estate": "IPRP.AS",
        "communication_services": "STT.PA",
    }
    assert list(sectors.us.by_sector()) == list(SECTORS)
    assert list(sectors.europe.by_sector()) == list(SECTORS)


def test_the_checked_in_file_is_tracked() -> None:
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "assets/market.toml"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )

    assert tracked.returncode == 0, tracked.stderr


def test_tickers_are_normalised(tmp_path: Path) -> None:
    path = changed(tmp_path, (US, 'us = " spy "'), (EUROPE, 'europe = "imeu.as"'))

    indices = load_market_config(path).regime.indices

    assert (indices.us, indices.europe) == ("SPY", "IMEU.AS")


def test_a_missing_file_says_to_copy_the_repositorys(tmp_path: Path) -> None:
    message = problems(tmp_path / MARKET_FILE)

    assert str(tmp_path / MARKET_FILE) in message
    assert "doesn't exist" in message
    assert "copy the repository's assets/market.toml" in message


def test_an_unreadable_file(tmp_path: Path) -> None:
    (tmp_path / MARKET_FILE).mkdir()

    assert "can't be read" in problems(tmp_path / MARKET_FILE)


def test_invalid_toml(tmp_path: Path) -> None:
    path = changed(tmp_path, (THRESHOLD, "high_volatility ="))

    assert "isn't valid TOML" in problems(path)


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (
            THRESHOLD,
            "high_volatility = 25",
            ["regime.high_volatility = 25: Input should be less than 1"],
        ),
        (
            THRESHOLD,
            "high_volatility = 0",
            ["regime.high_volatility = 0: Input should be greater than 0"],
        ),
        (THRESHOLD, "high_volatility = nan", ["regime.high_volatility = nan:"]),
        (THRESHOLD, 'high_volatility = "0.25"', ["regime.high_volatility = '0.25':"]),
        (THRESHOLD, "", ["regime.high_volatility: missing"]),
        (
            THRESHOLD,
            f"{THRESHOLD}\nhigh_volatilty = 0.25",
            ["regime.high_volatilty = 0.25: not a known key"],
        ),
        (US, 'us = "IMEU.AS"', ["regime.indices.us = 'IMEU.AS': not a US ticker"]),
        (EUROPE, 'europe = "SPY"', ["regime.indices.europe = 'SPY': a US ticker"]),
        (US, 'us = "EURUSD=X"', ["regime.indices.us = 'EURUSD=X': an exchange rate"]),
        (
            EUROPE,
            'europe = "EURUSD=X"',
            ["regime.indices.europe = 'EURUSD=X': an exchange rate"],
        ),
        (
            EUROPE,
            'europe = "VOD.L"',
            ["regime.indices.europe = 'VOD.L':", "outside the universe"],
        ),
        (US, 'us = "^GSPC"', ["regime.indices.us = '^GSPC':", "isn't a ticker"]),
        ('energy = "XLE"', "", ["sectors.us.energy: missing"]),
        (
            "[sectors.us]",
            '[sectors.us]\ntech = "XLK"',
            ["sectors.us.tech = 'XLK': not a known key"],
        ),
        (
            'energy = "XLE"',
            'energy = "STN.PA"',
            ["sectors.us.energy = 'STN.PA': not a US ticker"],
        ),
        (
            'energy = "STN.PA"',
            'energy = "XLE"',
            ["sectors.europe.energy = 'XLE': a US ticker"],
        ),
        (
            'energy = "STN.PA"',
            'energy = "EURUSD=X"',
            ["sectors.europe.energy = 'EURUSD=X': an exchange rate"],
        ),
        (
            'energy = "XLE"',
            'energy = " xlk "',
            ["sectors.us.energy = ' xlk ': already the fund for technology"],
        ),
    ],
)
def test_a_value_it_cant_accept_names_key_value_and_problem(
    tmp_path: Path, old: str, new: str, expected: list[str]
) -> None:
    # @AC7
    message = problems(changed(tmp_path, (old, new)))

    for part in expected:
        assert part in message


def test_every_problem_is_listed(tmp_path: Path) -> None:
    # @AC7
    path = changed(
        tmp_path,
        (THRESHOLD, "high_volatility = 25"),
        (US, 'us = "IMEU.AS"'),
        (EUROPE, 'europe = "SPY"'),
    )

    lines = problems(path).splitlines()

    assert len(lines) == 4
    assert str(path) in lines[0]
    assert "regime.high_volatility = 25" in lines[1]
    assert "regime.indices.us = 'IMEU.AS'" in lines[2]
    assert "regime.indices.europe = 'SPY'" in lines[3]


def test_a_missing_sector_table(tmp_path: Path) -> None:
    # @AC7
    text = CHECKED_IN.read_text()
    path = tmp_path / MARKET_FILE
    path.write_text(text[: text.index("[sectors.europe]")])

    assert "sectors.europe: missing" in problems(path)


def test_a_bad_fund_and_a_double_one_are_both_listed(tmp_path: Path) -> None:
    # @AC7
    path = changed(
        tmp_path,
        ('energy = "XLE"', 'energy = "STN.PA"'),
        ('utilities = "XLU"', 'utilities = "XLK"'),
    )

    message = problems(path)

    assert "sectors.us.energy = 'STN.PA': not a US ticker" in message
    assert "sectors.us.utilities = 'XLK': already the fund for technology" in message
