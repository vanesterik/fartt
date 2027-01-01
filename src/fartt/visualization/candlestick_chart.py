"""A stock's daily candles, moving averages and volume as a PNG, without I/O."""

import io
import textwrap
import threading
from collections.abc import Sequence
from datetime import date
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter
from PIL import Image
from talib import SMA

from fartt.constants import (
    BLACK,
    HONOLULU_BLUE,
    IMPERIAL_RED_MAIN,
    PERSIAN_GREEN_MAIN,
    YELLOW_SEA,
)
from fartt.data import Candle

WIDTH, HEIGHT = 1200, 750
DPI = 100
PALETTE_COLORS = 64
AVERAGE_COLORS = {20: YELLOW_SEA, 50: HONOLULU_BLUE, 200: BLACK}
MAX_NAME = 50
MAX_DATES = 7

# Agg draws off-screen: nothing may open a window.
mpl.use("Agg")
# pyplot and the styles of mplfinance are global state, and the server runs
# tools in threads, so one chart is drawn at a time.
_DRAWING = threading.Lock()
_MARKET = mpf.make_marketcolors(
    up=PERSIAN_GREEN_MAIN,
    down=IMPERIAL_RED_MAIN,
    edge="inherit",
    wick="inherit",
    volume="inherit",
)
# vcedge: mplfinance outlines the volume bars in blue otherwise.
_STYLE = mpf.make_mpf_style(
    base_mpf_style="tradingview",
    marketcolors=_MARKET | {"vcedge": _MARKET["volume"]},
)


def has_volume(candles: Sequence[Candle]) -> bool:
    """Whether any of the candles traded, which an exchange rate's never do."""
    return any(c.volume > 0 for c in candles)


def chart_title(
    ticker: str, name: str, currency: str, last: date, *, stale: bool
) -> str:
    """The chart's title, marked when the data is stale, with a long name cut."""
    short = textwrap.shorten(name, MAX_NAME, placeholder="...")
    marker = " [STALE]" if stale else ""
    return f"{ticker} - {short} ({currency}), {last.isoformat()}{marker}"


def draw_candlestick_chart(
    candles: Sequence[Candle], count: int, averages: Sequence[int], title: str
) -> bytes:
    """
    A PNG of the last `count` candles with the SMAs of `averages`, calculated
    over all of `candles`, and volume below, reduced to a small palette.
    """
    buffer = io.BytesIO()
    with _DRAWING:
        try:
            build_figure(candles, count, averages, title).savefig(  # pyright: ignore[reportUnknownMemberType] -- savefig's kwargs are untyped upstream
                buffer, format="png", dpi=DPI
            )
        finally:
            # Every pyplot figure is made under this lock, and mplfinance may
            # fail after it has created one.
            plt.close("all")
    buffer.seek(0)
    small = io.BytesIO()
    with Image.open(buffer) as image:
        # The default method turns the SMA 50's blue into the candles' green.
        image.convert("RGB").quantize(
            PALETTE_COLORS, method=Image.Quantize.FASTOCTREE
        ).save(small, format="png", optimize=True)
    return small.getvalue()


def build_figure(
    candles: Sequence[Candle], count: int, averages: Sequence[int], title: str
) -> Figure:
    """The chart of `draw_candlestick_chart` as an open pyplot figure."""
    drawn = candles[-count:]
    closes = np.array([c.close for c in candles], dtype=np.float64)
    lines = {p: SMA(closes, timeperiod=p)[-count:] for p in averages}
    frame = pd.DataFrame(
        {
            "Open": [c.open for c in drawn],
            "High": [c.high for c in drawn],
            "Low": [c.low for c in drawn],
            "Close": [c.close for c in drawn],
            "Volume": [c.volume for c in drawn],
        },
        index=pd.DatetimeIndex([c.date for c in drawn]),
    )
    options: dict[str, Any] = {}
    if lines:
        # secondary_y: mplfinance otherwise moves a far-away average to a
        # second, hidden axis.
        options["addplot"] = [
            mpf.make_addplot(
                line,
                color=AVERAGE_COLORS[period],
                label=f"SMA {period}",
                width=1.2,
                secondary_y=False,
            )
            for period, line in lines.items()
        ]
    volume = has_volume(drawn)
    if volume:
        options |= {"volume": True, "panel_ratios": (4, 1)}
    figure, axes = mpf.plot(
        frame,
        type="candle",
        style=_STYLE,
        figsize=(WIDTH / DPI, HEIGHT / DPI),
        xrotation=0,
        returnfig=True,
        **options,
    )

    price, bottom = axes[0], axes[2] if volume else axes[0]
    # The positions are fixed because mplfinance's own layout leaves an empty
    # band on the left and cuts off the price labels on the right.
    for panel in axes[:2]:
        panel.set_position(
            (0.02, 0.26, 0.91, 0.64) if volume else (0.02, 0.06, 0.91, 0.84)
        )
    # The limits are set so averages outside the candles' range stay in view.
    shown = [c.low for c in drawn] + [c.high for c in drawn]
    for line in lines.values():
        shown += [float(v) for v in line if not np.isnan(v)]
    low, high = min(shown), max(shown)
    margin = (high - low) * 0.04 or abs(high) * 0.01 or 1.0
    price.set_ylim(low - margin, high + margin)
    price.set_ylabel("")
    price.ticklabel_format(axis="y", style="plain", useOffset=False)
    if lines:
        price.legend(
            loc="lower left", bbox_to_anchor=(-0.005, 1.0), ncols=3, frameon=False
        )
    if volume:
        for panel in axes[2:4]:
            panel.set_position((0.02, 0.06, 0.91, 0.18))
        bottom.set_ylim(0, max(c.volume for c in drawn) * 1.05)
        bottom.yaxis.set_major_formatter(EngFormatter(sep=""))
        bottom.set_ylabel("")
        bottom.text(0.005, 0.95, "Volume", transform=bottom.transAxes, va="top")
    last = len(drawn) - 1
    ticks = sorted({round(i * last / (MAX_DATES - 1)) for i in range(MAX_DATES)})
    bottom.set_xticks(ticks, [f"{drawn[i].date:%d %b %Y}" for i in ticks])
    figure.text(0.02, 0.955, title, fontsize=13, parse_math=False)
    return figure
