import subprocess
from pathlib import Path

import pytest

from fartt.screen_config import SCREEN_FILE, ScreenConfigError, load_screen_config

ROOT = Path(__file__).resolve().parents[1]
CHECKED_IN = ROOT / "assets" / SCREEN_FILE

CAP = "min_market_cap = 2_000_000_000"
TURNOVER = "min_daily_turnover = 5_000_000"
PROFIT = "require_profit = true"
DEBT = "max_net_debt_to_ebitda = 4"


def changed(tmp_path: Path, *changes: tuple[str, str]) -> Path:
    """A copy of the checked-in file with each `(old, new)` replaced."""
    text = CHECKED_IN.read_text()
    for old, new in changes:
        assert old in text
        text = text.replace(old, new)
    path = tmp_path / SCREEN_FILE
    path.write_text(text)
    return path


def problems(path: Path) -> str:
    with pytest.raises(ScreenConfigError) as raised:
        load_screen_config(path)
    return str(raised.value)


def test_the_checked_in_file_holds_the_specs_values() -> None:
    config = load_screen_config(CHECKED_IN)

    assert config.source == CHECKED_IN.resolve()
    assert config.thresholds.model_dump() == {
        "min_market_cap": 2_000_000_000,
        "min_daily_turnover": 5_000_000,
        "require_profit": True,
        "max_net_debt_to_ebitda": 4,
        "require_above_200_day_average": True,
    }


def test_the_checked_in_file_is_tracked() -> None:
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "assets/screen.toml"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )

    assert tracked.returncode == 0, tracked.stderr


def test_a_missing_file_says_to_copy_the_repositorys(tmp_path: Path) -> None:
    message = problems(tmp_path / SCREEN_FILE)

    assert str(tmp_path / SCREEN_FILE) in message
    assert "doesn't exist" in message
    assert "copy the repository's assets/screen.toml" in message


def test_an_unreadable_file(tmp_path: Path) -> None:
    (tmp_path / SCREEN_FILE).mkdir()

    assert "can't be read" in problems(tmp_path / SCREEN_FILE)


def test_invalid_toml(tmp_path: Path) -> None:
    path = changed(tmp_path, (CAP, "min_market_cap ="))

    assert "isn't valid TOML" in problems(path)


def test_zero_amounts_are_accepted(tmp_path: Path) -> None:
    path = changed(
        tmp_path, (CAP, "min_market_cap = 0"), (TURNOVER, "min_daily_turnover = 0")
    )

    thresholds = load_screen_config(path).thresholds

    assert (thresholds.min_market_cap, thresholds.min_daily_turnover) == (0, 0)


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (
            CAP,
            "min_market_cap = -1",
            "min_market_cap = -1: Input should be greater than or equal to 0",
        ),
        (
            TURNOVER,
            "min_daily_turnover = -1",
            "min_daily_turnover = -1: Input should be greater than or equal to 0",
        ),
        (
            CAP,
            "min_market_cap = inf",
            "min_market_cap = inf: Input should be a finite number",
        ),
        (
            DEBT,
            "max_net_debt_to_ebitda = 0",
            "max_net_debt_to_ebitda = 0: Input should be greater than 0",
        ),
        (DEBT, "max_net_debt_to_ebitda = nan", "max_net_debt_to_ebitda = nan:"),
        (DEBT, 'max_net_debt_to_ebitda = "4"', "max_net_debt_to_ebitda = '4':"),
        (PROFIT, "require_profit = 1", "require_profit = 1:"),
        (CAP, "", "min_market_cap: missing"),
        (CAP, f"{CAP}\nmin_price = 5", "min_price = 5: not a known key"),
    ],
)
def test_a_value_it_cant_accept_names_key_value_and_problem(
    tmp_path: Path, old: str, new: str, expected: str
) -> None:
    # @AC6
    assert expected in problems(changed(tmp_path, (old, new)))


def test_every_problem_is_listed(tmp_path: Path) -> None:
    # @AC6
    path = changed(
        tmp_path,
        (CAP, "min_market_cap = -1"),
        (PROFIT, "require_profit = 1"),
        (DEBT, "max_net_debt_to_ebitda = 0"),
    )

    lines = problems(path).splitlines()

    assert len(lines) == 4
    assert str(path) in lines[0]
