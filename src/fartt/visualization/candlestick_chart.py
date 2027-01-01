"""A stock's daily candles, averages, volume, RSI and MACD as a PNG, without I/O."""

import io
import textwrap
import threading
from collections.abc import Collection, Sequence
from datetime import date
from typing import Any, Literal, NamedTuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter
from PIL import Image
from talib import SMA

from fartt.constants import (
    BLACK,
    FOREST_GREEN,
    HONOLULU_BLUE,
    IMPERIAL_RED_MAIN,
    PERSIAN_GREEN_MAIN,
    ROYAL_PURPLE,
    SIGNAL_RED,
    YELLOW_SEA,
)
from fartt.data import Candle
from fartt.technical.indicators import (
    DEFAULT_CONFIG,
    macd_lines,
    round_value,
    rsi_line,
)

WIDTH, HEIGHT = 1200, 1000
DPI = 100
PALETTE_COLORS = 48
AVERAGE_COLORS = {20: YELLOW_SEA, 50: HONOLULU_BLUE, 200: BLACK}
# The panels between TOP and BOTTOM, GAP apart, with their relative heights, all
# as shares of the image.
LEFT, PANEL_WIDTH = 0.02, 0.91
TOP, BOTTOM, GAP = 0.925, 0.045, 0.015
PANEL_HEIGHTS = {"price": 6, "volume": 1.3, "rsi": 1.5, "macd": 1.5}
# Fixed, so charts can be compared: every RSI fits, 0 and 100 included.
RSI_LIMITS = (-4, 104)
MOMENTUM_COLORS = {"rsi": ROYAL_PURPLE, "macd": HONOLULU_BLUE, "signal": YELLOW_SEA}
MAX_NAME = 50
MAX_DATES = 7
BAND_COLORS = {"support": FOREST_GREEN, "resistance": SIGNAL_RED}
# The least a stronger zone is darker than a weaker one on its side, on a shade
# of 0 to 1: room for three zones.
SHADE_STEP = 0.4
# The share of the width kept free for labels, and a label's height in pixels.
LABEL_MARGIN = 0.16
LABEL_HEIGHT = 18
PLAN_COLORS = {"target": FOREST_GREEN, "entry": ROYAL_PURPLE, "stop": SIGNAL_RED}
# The least share of the width left of a call's session, for its plan's labels,
# and what the exit's label takes.
PLAN_MARGIN = 0.12
EXIT_MARGIN = 0.11

# Every colour the panels, lines, candles and marks are drawn in, which the
# palette holds as it is.
INKS = (
    BLACK,
    FOREST_GREEN,
    HONOLULU_BLUE,
    IMPERIAL_RED_MAIN,
    PERSIAN_GREEN_MAIN,
    ROYAL_PURPLE,
    SIGNAL_RED,
    YELLOW_SEA,
)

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


Side = Literal["support", "resistance"]
Momentum = Literal["rsi", "macd"]


class Band(NamedTuple):
    """A support or resistance zone to draw."""

    side: Side
    low: float
    high: float
    strength: int
    # Whether the price axis stretches to show it.
    within_reach: bool


class Mark(NamedTuple):
    """A fill or exit to draw: its session, which is a drawn one, and price."""

    session: date
    price: float


class PlanLines(NamedTuple):
    """A trade plan's prices."""

    target: float
    entry: float
    stop: float


class CallMarks(NamedTuple):
    """A recorded call to draw; its session is a drawn one."""

    session: date
    plan: PlanLines | None = None
    fill: Mark | None = None
    exit: Mark | None = None
    exit_reason: str = ""


class PriceView(NamedTuple):
    """The price axis' limits, and which bands are drawn within them."""

    low: float
    high: float
    drawn: list[Band]
    off_chart: list[Band]


def price_view(
    candles: Sequence[Candle],
    count: int,
    averages: Sequence[int],
    bands: Sequence[Band] = (),
    call: CallMarks | None = None,
) -> PriceView:
    """
    The price axis over the last `count` candles, their averages, the prices of
    `call` and every band within reach. A band beyond reach is drawn only if it fits in that range.
    """
    drawn = candles[-count:]
    shown = [c.low for c in drawn] + [c.high for c in drawn]
    for line in _average_lines(candles, count, averages).values():
        shown += [float(v) for v in line if not np.isnan(v)]
    for band in bands:
        if band.within_reach:
            shown += [band.low, band.high]
    if call is not None:
        shown += call.plan or ()
        shown += [mark.price for mark in (call.fill, call.exit) if mark]
    low, high = min(shown), max(shown)
    margin = (high - low) * 0.04 or abs(high) * 0.01 or 1.0
    low, high = low - margin, high + margin
    fitting = [b for b in bands if low <= b.low and b.high <= high]
    return PriceView(low, high, fitting, [b for b in bands if b not in fitting])


def band_shades(strengths: Sequence[int]) -> list[float]:
    """
    How dark each zone of one side is, from 0 to 1: its strength as a fraction,
    moved where needed to keep it SHADE_STEP from the next zone's.
    """
    ranked = sorted(set(strengths))
    shades: dict[int, float] = {}
    weaker = -SHADE_STEP
    for strength in ranked:
        weaker = shades[strength] = max(strength / 100, weaker + SHADE_STEP)
    stronger = 1 + SHADE_STEP
    for strength in reversed(ranked):
        stronger = shades[strength] = min(shades[strength], stronger - SHADE_STEP)
    return [shades[strength] for strength in strengths]


def spread_labels(
    centres: Sequence[float], height: float, low: float, high: float
) -> list[float]:
    """
    Centres for labels of `height`, in the order given, moved as far as needed
    so none overlap and all lie between `low` and `high`.
    """
    order = sorted(range(len(centres)), key=lambda i: centres[i])
    placed = list(centres)
    floor = low + height / 2
    for i in order:
        placed[i] = max(placed[i], floor)
        floor = placed[i] + height
    ceiling = high - height / 2
    for i in reversed(order):
        placed[i] = min(placed[i], ceiling)
        ceiling = placed[i] - height
    return placed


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


def call_title(
    ticker: str, call_id: int, direction: str, session: date, *, stale: bool
) -> str:
    """The title of a recorded call's chart, marked when the data is stale."""
    marker = " [STALE]" if stale else ""
    return f"{ticker} · call {call_id} · {direction} · {session.isoformat()}{marker}"


def draw_candlestick_chart(
    candles: Sequence[Candle],
    count: int,
    averages: Sequence[int],
    title: str,
    bands: Sequence[Band] = (),
    call: CallMarks | None = None,
    momentum: Collection[Momentum] = (),
) -> bytes:
    """
    A PNG of the last `count` candles with the SMAs of `averages`, calculated
    over all of `candles`, the `bands` that `price_view` fits on the price panel,
    a recorded `call`, volume below, and the panels of `momentum` under that,
    reduced to a small palette.
    """
    buffer = io.BytesIO()
    with _DRAWING:
        try:
            figure = build_figure(
                candles, count, averages, title, bands, call, momentum
            )
            # The price panel's only patches are the bands.
            fills = [to_rgb(p.get_facecolor()) for p in figure.axes[0].patches]
            exact = [*map(to_rgb, INKS), *fills]
            figure.savefig(  # pyright: ignore[reportUnknownMemberType] -- savefig's kwargs are untyped upstream
                buffer, format="png", dpi=DPI
            )
        finally:
            # Every pyplot figure is made under this lock, and mplfinance may
            # fail after it has created one.
            plt.close("all")
    buffer.seek(0)
    small = io.BytesIO()
    with Image.open(buffer) as image:
        _reduce(image.convert("RGB"), exact).save(small, format="png", optimize=True)
    return small.getvalue()


def build_figure(
    candles: Sequence[Candle],
    count: int,
    averages: Sequence[int],
    title: str,
    bands: Sequence[Band] = (),
    call: CallMarks | None = None,
    momentum: Collection[Momentum] = (),
) -> Figure:
    """The chart of `draw_candlestick_chart` as an open pyplot figure."""
    drawn = candles[-count:]
    lines = _average_lines(candles, count, averages)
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
    volume = has_volume(drawn)
    names = ["price", *(["volume"] if volume else [])]
    names += [name for name in ("rsi", "macd") if name in momentum]
    # secondary_y: mplfinance otherwise moves a far-away average to a second,
    # hidden axis.
    plots = [
        mpf.make_addplot(
            line,
            color=AVERAGE_COLORS[period],
            label=f"SMA {period}",
            width=1.2,
            secondary_y=False,
        )
        for period, line in lines.items()
    ]
    closes = np.array([c.close for c in candles], dtype=np.float64)
    series: dict[str, npt.NDArray[np.float64]] = {}
    if "rsi" in names:
        series["rsi"] = rsi_line(closes)[-count:]
        plots.append(_momentum_plot(series["rsi"], "rsi", names.index("rsi")))
    if "macd" in names:
        series["macd"], series["signal"], series["histogram"] = (
            line[-count:] for line in macd_lines(closes)
        )
        panel = names.index("macd")
        plots.append(
            mpf.make_addplot(
                series["histogram"],
                type="bar",
                color=[
                    PERSIAN_GREEN_MAIN if value >= 0 else IMPERIAL_RED_MAIN
                    for value in series["histogram"]
                ],
                panel=panel,
                secondary_y=False,
            )
        )
        plots += [_momentum_plot(series[n], n, panel) for n in ("macd", "signal")]
    options: dict[str, Any] = {"addplot": plots} if plots else {}
    if volume:
        options["volume"] = True
    if len(names) > 1:
        options["panel_ratios"] = tuple(PANEL_HEIGHTS[name] for name in names)
    figure, axes = mpf.plot(
        frame,
        type="candle",
        style=_STYLE,
        figsize=(WIDTH / DPI, HEIGHT / DPI),
        xrotation=0,
        returnfig=True,
        **options,
    )

    # mplfinance gives each panel two axes, of which the second stays empty. The
    # positions are fixed because its own layout leaves an empty band on the left
    # and cuts off the price labels on the right.
    panels = dict(zip(names, axes[::2], strict=True))
    unit = (TOP - BOTTOM - GAP * (len(names) - 1)) / sum(
        PANEL_HEIGHTS[name] for name in names
    )
    top = TOP
    for i, name in enumerate(names):
        height = PANEL_HEIGHTS[name] * unit
        for panel in axes[2 * i : 2 * i + 2]:
            panel.set_position((LEFT, top - height, PANEL_WIDTH, height))
            panel.set_ylabel("")
        # Smooth edges on hundreds of candles and bars make the file too large
        # for its limit.
        for artist in [*panels[name].collections, *panels[name].patches]:
            artist.set_antialiased(False)
        top -= height + GAP

    price = panels["price"]
    # The limits are set so averages outside the candles' range stay in view.
    view = price_view(candles, count, averages, bands, call)
    price.set_ylim(view.low, view.high)
    edge = price.get_xlim()[1]
    days = [c.date for c in drawn]
    _make_room(price, view, call, days, labels=bool(series))
    if view.drawn:
        _draw_bands(price, view, edge, call.session if call else days[-1])
    if call is not None:
        for panel in panels.values():
            panel.axvline(
                days.index(call.session),
                color=BLACK,
                linestyle=":",
                linewidth=1.2,
                zorder=2.1,
            )
        _draw_call(price, view, edge, call, days)
    price.ticklabel_format(axis="y", style="plain", useOffset=False)
    if lines or (call and call.fill):
        price.legend(
            loc="lower left", bbox_to_anchor=(-0.005, 1.0), ncols=4, frameon=False
        )
    if volume:
        bottom = panels["volume"]
        bottom.set_ylim(0, max(c.volume for c in drawn) * 1.05)
        bottom.yaxis.set_major_formatter(EngFormatter(sep=""))
        _name_panel(bottom, "Volume")
    if "rsi" in panels:
        _finish_rsi(panels["rsi"], series["rsi"], edge)
    if "macd" in panels:
        _finish_macd(
            panels["macd"],
            {"macd": series["macd"], "signal": series["signal"]},
            series["histogram"],
            edge,
        )
    last = len(drawn) - 1
    ticks = sorted({round(i * last / (MAX_DATES - 1)) for i in range(MAX_DATES)})
    panels[names[-1]].set_xticks(ticks, [f"{drawn[i].date:%d %b %Y}" for i in ticks])
    figure.text(LEFT, 0.966, title, fontsize=13, parse_math=False)
    return figure


def _momentum_plot(
    line: npt.NDArray[np.float64], name: str, panel: int
) -> dict[str, Any]:
    return mpf.make_addplot(
        line, color=MOMENTUM_COLORS[name], width=1.2, panel=panel, secondary_y=False
    )


def _name_panel(panel: Any, name: str) -> None:
    panel.text(0.005, 0.95, name, transform=panel.transAxes, va="top")


def _finish_rsi(panel: Any, line: npt.NDArray[np.float64], edge: float) -> None:
    """The RSI panel's limits, its overbought and oversold lines and last value."""
    config = DEFAULT_CONFIG.rsi
    panel.set_ylim(*RSI_LIMITS)
    panel.set_yticks([config.oversold, config.overbought])
    for level in (config.oversold, config.overbought):
        panel.axhline(level, color=BLACK, linestyle="--", linewidth=0.8, zorder=1)
    _name_panel(panel, f"RSI {config.period}")
    _label_values(panel, {"RSI": (line[-1], MOMENTUM_COLORS["rsi"])}, edge)


def _finish_macd(
    panel: Any,
    lines: dict[str, npt.NDArray[np.float64]],
    histogram: npt.NDArray[np.float64],
    edge: float,
) -> None:
    """The MACD panel's limits, its zero line and the last values, named."""
    config = DEFAULT_CONFIG.macd
    shown = np.concatenate([*lines.values(), histogram, [0.0]])
    low, high = float(np.nanmin(shown)), float(np.nanmax(shown))
    margin = (high - low) * 0.08 or 1.0
    panel.set_ylim(low - margin, high + margin)
    panel.ticklabel_format(axis="y", style="plain", useOffset=False)
    panel.axhline(0, color=BLACK, linewidth=0.8, zorder=1)
    _name_panel(
        panel,
        f"MACD {config.fast_period}, {config.slow_period}, {config.signal_period}",
    )
    last = histogram[-1]
    _label_values(
        panel,
        {
            "MACD": (lines["macd"][-1], MOMENTUM_COLORS["macd"]),
            "Signal": (lines["signal"][-1], MOMENTUM_COLORS["signal"]),
            "Histogram": (last, PERSIAN_GREEN_MAIN if last >= 0 else IMPERIAL_RED_MAIN),
        },
        edge,
    )


def _label_values(
    panel: Any, values: dict[str, tuple[float, str]], edge: float
) -> None:
    """Each name with its value at `edge`, in a box of its line's colour."""
    low, high = panel.get_ylim()
    centres = spread_labels(
        [value for value, _ in values.values()],
        _label_height(panel, low, high),
        low,
        high,
    )
    for (name, (value, color)), centre in zip(values.items(), centres, strict=True):
        panel.text(
            edge,
            centre,
            # Adding 0.0 turns a rounded -0.0 into 0.0.
            f"{name} {round_value(value) + 0.0}",
            va="center",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": color, "pad": 1},
        )


def _average_lines(
    candles: Sequence[Candle], count: int, averages: Sequence[int]
) -> dict[int, npt.NDArray[np.float64]]:
    closes = np.array([c.close for c in candles], dtype=np.float64)
    return {p: SMA(closes, timeperiod=p)[-count:] for p in averages}


def _reduce(
    image: Image.Image, exact: Sequence[tuple[float, float, float]]
) -> Image.Image:
    """`image` in a palette of PALETTE_COLORS that holds the `exact` colours."""
    # The default method turns the SMA 50's blue into the candles' green.
    reduced = image.quantize(
        PALETTE_COLORS - len(exact), method=Image.Quantize.FASTOCTREE
    )
    # The reduction shifts the lines' colours and merges tints as close as two
    # bands' fills, and Pillow's mapping to a given palette is only approximate, so
    # their pixels are set here.
    palette = reduced.getpalette() or []
    pixels = np.asarray(image, dtype=np.int16)
    indices = np.array(reduced)
    for color in exact:
        rgb = [round(part * 255) for part in color]
        indices[(np.abs(pixels - rgb) <= 1).all(axis=-1)] = len(palette) // 3
        palette += rgb
    result = Image.fromarray(indices)
    result.putpalette(palette)
    return result


def _tint(color: str, share: float) -> tuple[float, float, float]:
    """`color` mixed with white, opaque so overlaps don't add up."""
    red, green, blue = (1 - (1 - part) * share for part in to_rgb(color))
    return red, green, blue


def _make_room(
    price: Any,
    view: PriceView,
    call: CallMarks | None,
    days: Sequence[date],
    *,
    labels: bool,
) -> None:
    """
    Widen the panels, which share their dates, for the labels: right of the last
    candle for bands, `labels` of other panels and a plan, whose lines need length
    there on a new call, and left of the call for its plan.
    """
    left, right = price.get_xlim()
    plan = call.plan if call else None
    if view.drawn or plan or labels:
        right = left + (right - left) / (1 - LABEL_MARGIN)
    if call and plan:
        called = days.index(call.session)
        left = min(left, (called - PLAN_MARGIN * right) / (1 - PLAN_MARGIN))
    price.set_xlim(left, right)


def _label_height(panel: Any, low: float, high: float) -> float:
    """LABEL_HEIGHT in units of the panel's axis, which runs from `low` to `high`."""
    pixels = panel.get_position().height * HEIGHT
    return LABEL_HEIGHT / pixels * (high - low)


def _draw_bands(price: Any, view: PriceView, edge: float, session: date) -> None:
    """The view's bands behind everything on the price panel, labelled at `edge`."""
    centres = spread_labels(
        [(band.low + band.high) / 2 for band in view.drawn],
        _label_height(price, view.low, view.high),
        view.low,
        view.high,
    )
    for side, color in BAND_COLORS.items():
        mine = [
            (b, y) for b, y in zip(view.drawn, centres, strict=True) if b.side == side
        ]
        shades = band_shades([band.strength for band, _ in mine])
        for (band, centre), shade in zip(mine, shades, strict=True):
            fill = _tint(color, 0.08 + 0.35 * shade)
            price.axhspan(
                band.low,
                band.high,
                facecolor=fill,
                edgecolor=_tint(color, 0.75),
                linewidth=1,
                zorder=0.2,
            )
            # The fill behind the text hides the grid and the band's edges.
            price.text(
                edge,
                centre,
                f"{side[0].upper()} {band.low:g}-{band.high:g} · {band.strength}",
                va="center",
                fontsize=9,
                bbox={"facecolor": fill, "edgecolor": "none", "pad": 1},
            )
    price.text(
        1.0,
        1.02,
        f"Zones as of {session.isoformat()}",
        transform=price.transAxes,
        ha="right",
    )


def _draw_call(
    price: Any, view: PriceView, edge: float, call: CallMarks, days: Sequence[date]
) -> None:
    """The call's plan from its session on, and its fill and exit."""
    called = days.index(call.session)
    left, right = price.get_xlim()
    white = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    height = _label_height(price, view.low, view.high)
    if call.plan is not None:
        centres = spread_labels(call.plan, height, view.low, view.high)
        for (name, color), value, centre in zip(
            PLAN_COLORS.items(), call.plan, centres, strict=True
        ):
            price.plot([called, right], [value, value], color=color, linewidth=1.5)
            price.text(
                called - 0.005 * (right - left),
                centre,
                f"{name.capitalize()} {value:g}",
                color=color,
                ha="right",
                va="center",
                fontsize=9,
                bbox=white,
            )
    for mark, shape, label in ((call.fill, "^", "Fill"), (call.exit, "X", None)):
        if mark is not None:
            price.scatter(
                days.index(mark.session),
                mark.price,
                s=70,
                marker=shape,
                color=ROYAL_PURPLE,
                edgecolors="white",
                linewidths=0.8,
                zorder=4,
                label=label,
            )
    if call.exit is not None:
        x = days.index(call.exit.session)
        fits = x + EXIT_MARGIN * (right - left) < edge
        # Away from the nearest edge, and clear of a plan's label at its price.
        up = call.exit.price < (view.low + view.high) / 2
        price.text(
            x,
            call.exit.price + (1.2 if up else -1.2) * height,
            f"Exit: {call.exit_reason}",
            color=ROYAL_PURPLE,
            ha="left" if fits else "right",
            va="center",
            fontsize=9,
            bbox=white,
        )
