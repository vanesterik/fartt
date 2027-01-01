# Only what fartt calls.
from typing import Any

import pandas as pd
from curl_cffi.requests import Response, Session

class Ticker:
    def __init__(
        self, ticker: str, session: Session[Response] | None = None
    ) -> None: ...
    @property
    def info(self) -> dict[str, Any]: ...
    def history(self, **kwargs: Any) -> pd.DataFrame: ...
    def get_news(self, count: int = ..., tab: str = ...) -> list[dict[str, Any]]: ...
    @property
    def income_stmt(self) -> pd.DataFrame: ...
    @property
    def ttm_income_stmt(self) -> pd.DataFrame: ...
    @property
    def cash_flow(self) -> pd.DataFrame: ...
    @property
    def ttm_cash_flow(self) -> pd.DataFrame: ...
    @property
    def balance_sheet(self) -> pd.DataFrame: ...
    @property
    def quarterly_balance_sheet(self) -> pd.DataFrame: ...

class _Debug:
    hide_exceptions: bool

class _Config:
    debug: _Debug

config: _Config

class EquityQuery:
    def __init__(self, operator: str, operand: list[Any]) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @property
    def valid_values(self) -> dict[str, Any]: ...

def screen(
    query: EquityQuery,
    *,
    offset: int = ...,
    size: int = ...,
    sortField: str = ...,
    sortAsc: bool = ...,
) -> dict[str, Any]: ...
