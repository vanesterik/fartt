"""
What the operator's config files share: reading a TOML file from the assets
folder and wording what's wrong with it.

Each file has its own module with its own models (`risk_config.py`,
`market_config.py`, `screen_config.py`, `events_config.py`). The code holds no defaults: a file the
server can't read or a value it can't accept raises that module's
`ConfigFileError`, listing every problem, each with its key as a dotted path,
its value and what's wrong. A missing or bad events list doesn't stop the
server, unlike the others.

"""

import tomllib
from pathlib import Path
from typing import Any, ClassVar

from pydantic import ConfigDict

STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)


class ConfigFileError(ValueError):
    """A config file the server can't use, with every problem in it."""

    what: ClassVar[str]  # "risk config"; each subclass sets its own

    def __init__(self, path: Path, problems: list[str]) -> None:
        self.path = path
        self.problems = problems
        super().__init__(
            f"The {self.what} {path} can't be used:\n"
            + "\n".join(f"  - {problem}" for problem in problems)
        )


def read_toml(
    path: Path, file_name: str, error: type[ConfigFileError]
) -> dict[str, Any]:
    """
    What the TOML file at `path` holds. Raises `error` when it's missing
    (saying to copy the repository's `assets/<file_name>`), unreadable or not
    valid TOML.

    """
    try:
        text = path.read_bytes().decode("utf-8")
    except FileNotFoundError as cause:
        raise error(
            path,
            [
                (
                    f"it doesn't exist; copy the repository's assets/{file_name} "
                    "there and adjust it"
                )
            ],
        ) from cause
    except (OSError, UnicodeDecodeError) as cause:
        raise error(path, [f"it can't be read: {cause}"]) from cause
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as cause:
        raise error(path, [f"it isn't valid TOML: {cause}"]) from cause


def show(value: object) -> str:
    return repr(value)


def value_problem(error: Any) -> str:
    """One of pydantic's errors, with the key as a dotted path."""
    key = ".".join(str(part) for part in error["loc"])
    if error["type"] == "missing":
        return f"{key}: missing"
    if error["type"] == "extra_forbidden":
        return f"{key} = {show(error['input'])}: not a known key"
    # Pydantic puts "Value error, " before a validator's own message.
    message = error["msg"].removeprefix("Value error, ")
    return f"{key} = {show(error['input'])}: {message}"
