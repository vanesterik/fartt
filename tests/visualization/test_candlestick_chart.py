import io
import itertools
import random
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pytest
import talib
from PIL import Image

from fartt.data import Candle
from fartt.visualization.candlestick_chart import (
    BAND_COLORS,
    SHADE_STEP,
    Band,
    band_shades,
    build_figure,
    chart_title,
    draw_candlestick_chart,
    price_view,
    spread_labels,
)
from tests.fakes import stock_candle

AVERAGES = [20, 50, 200]


def walk(count: int, volume: float = 1e6) -> list[Candle]:
    """A volatile random walk, the same every run."""
    rng = random.Random(1)
    price, candles = 100.0, list[Candle]()
    for i in range(count):
        opened = price * (1 + rng.gauss(0, 0.02))
        price = opened * (1 + rng.gauss(0, 0.03))
        candles.append(
            Candle(
                date(2023, 1, 2) + timedelta(days=i),
                opened,
                max(opened, price) * 1.02,
                min(opened, price) * 0.98,
                price,
                rng.random() * volume,
            )
        )
    return candles


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def test_the_figure_has_the_averages_the_volume_and_the_title() -> None:
    candles = walk(400)
    figure = build_figure(candles, 120, AVERAGES, "A title")
    price, volume = figure.axes[0], figure.axes[2]
    legend = price.get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["SMA 20", "SMA 50", "SMA 200"]
    closes = np.array([c.close for c in candles])
    for line, period in zip(price.get_lines(), AVERAGES, strict=True):
        expected = talib.SMA(closes, timeperiod=period)[-120:]
        assert list(line.get_ydata()) == pytest.approx(list(expected))
    assert len(volume.patches) == 120
    assert price.get_xlim() == volume.get_xlim()
    assert [t.get_text() for t in figure.texts] == ["A title"]
    labels = [t.get_text() for t in volume.get_xticklabels()]
    assert labels[0] == f"{candles[-120].date:%d %b %Y}"
    assert labels[-1] == f"{candles[-1].date:%d %b %Y}"


def test_an_average_far_from_the_candles_is_in_view() -> None:
    first = date(2023, 1, 2)
    candles = [stock_candle(first + timedelta(days=i), 1000.0) for i in range(300)]
    candles += [stock_candle(first + timedelta(days=300 + i), 10.0) for i in range(30)]
    figure = build_figure(candles, 20, [200], "Fallen")
    price = figure.axes[0]
    low, high = price.get_ylim()
    values = list(price.get_lines()[0].get_ydata())
    assert low < 9.0
    assert high > max(values)


def test_without_volume_there_is_one_panel() -> None:
    figure = build_figure(walk(300, volume=0.0), 120, AVERAGES, "No volume")
    assert all(not axes.patches for axes in figure.axes)
    assert len({axes.get_position().bounds for axes in figure.axes}) == 1


@pytest.mark.parametrize("count", [20, 120, 500])
def test_the_png_has_its_size_and_stays_small(count: int) -> None:
    png = draw_candlestick_chart(walk(800), count, AVERAGES, "Walk")
    assert len(png) < 60_000
    with Image.open(io.BytesIO(png)) as image:
        assert (image.format, image.size) == ("PNG", (1200, 750))


def test_the_reduced_palette_keeps_the_colors_apart() -> None:
    png = draw_candlestick_chart(walk(800), 120, AVERAGES, "Walk")
    with Image.open(io.BytesIO(png)) as image:
        colors = [c for _, c in image.convert("RGB").getcolors(1000) or []]
    for wanted in [(255, 168, 14), (31, 119, 180), (39, 166, 154), (240, 83, 79)]:
        assert min(max(abs(a - b) for a, b in zip(wanted, c)) for c in colors) <= 5


@pytest.mark.parametrize("count", [1, 2, 5])
def test_a_few_sessions_are_drawn(count: int) -> None:
    assert draw_candlestick_chart(walk(count), 120, [], "Short")


def test_a_price_that_never_moves_is_drawn() -> None:
    day = date(2023, 1, 2)
    flat = [
        Candle(day + timedelta(days=i), 5.0, 5.0, 5.0, 5.0, 0.0) for i in range(300)
    ]
    assert draw_candlestick_chart(flat, 120, AVERAGES, "Flat")


def test_charts_drawn_at_once_are_the_same_as_one_at_a_time() -> None:
    histories = [walk(300), walk(300, volume=0.0)] * 4
    alone = [draw_candlestick_chart(h, 120, AVERAGES, "T") for h in histories]
    with ThreadPoolExecutor(4) as pool:
        together = list(
            pool.map(lambda h: draw_candlestick_chart(h, 120, AVERAGES, "T"), histories)
        )
    assert together == alone
    assert plt.get_fignums() == []


def test_the_title_names_the_stock_and_marks_stale_data() -> None:
    day = date(2026, 10, 29)
    title = chart_title("ASML.AS", "ASML Holding N.V.", "EUR", day, stale=False)
    assert title == "ASML.AS - ASML Holding N.V. (EUR), 2026-10-29"
    assert chart_title("ASML.AS", "ASML Holding N.V.", "EUR", day, stale=True) == (
        "ASML.AS - ASML Holding N.V. (EUR), 2026-10-29 [STALE]"
    )


def test_a_long_name_is_cut() -> None:
    title = chart_title(
        "X", "Very long name " * 10, "EUR", date(2026, 1, 2), stale=True
    )
    assert len(title) <= 80
    assert title.endswith("... (EUR), 2026-01-02 [STALE]")


def test_a_dollar_sign_in_a_name_is_drawn_as_it_is() -> None:
    assert draw_candlestick_chart(walk(30), 20, [20], r"A $\notmath$ name")


def crowded(candles: list[Candle]) -> list[Band]:
    """The most a chart holds: three zones a side, some of them touching."""
    last = candles[-1].close
    return [
        Band("support", last * 0.97, last * 0.99, 76, True),
        Band("support", last * 0.95, last * 0.97, 72, True),
        Band("support", last * 0.92, last * 0.93, 41, True),
        Band("resistance", last * 1.01, last * 1.03, 67, True),
        Band("resistance", last * 1.03, last * 1.04, 70, True),
        Band("resistance", last * 1.06, last * 1.09, 98, True),
    ]


def test_bands_cross_the_price_panel_behind_the_candles() -> None:
    # @AC1
    candles = walk(400)
    bands = crowded(candles)
    price = build_figure(candles, 120, AVERAGES, "Zones", bands).axes[0]
    assert [(p.get_y(), p.get_y() + p.get_height()) for p in price.patches] == [
        pytest.approx((b.low, b.high)) for b in bands
    ]
    assert all((p.get_x(), p.get_width()) == (0, 1) for p in price.patches)
    behind = min(a.get_zorder() for a in [*price.collections, *price.get_lines()])
    assert all(p.get_zorder() < behind for p in price.patches)


def test_the_stronger_band_is_darker_and_every_band_has_an_edge() -> None:
    # @AC3
    candles = walk(400)
    bands = crowded(candles)
    price = build_figure(candles, 120, AVERAGES, "Zones", bands).axes[0]
    fills = {b: p.get_facecolor() for b, p in zip(bands, price.patches, strict=True)}
    for side in BAND_COLORS:
        mine = sorted((b for b in bands if b.side == side), key=lambda b: b.strength)
        lightness = [sum(fills[b][:3]) for b in mine]
        assert all(a - b > 0.04 for a, b in itertools.pairwise(lightness))
    for band, (red, green, _, alpha) in fills.items():
        assert alpha == 1
        assert (green > red) == (band.side == "support")
    for patch in price.patches:
        assert patch.get_linewidth() >= 1
        assert sum(patch.get_edgecolor()[:3]) < sum(patch.get_facecolor()[:3]) - 0.3


@pytest.mark.parametrize("count", [20, 120, 500])
@pytest.mark.parametrize(
    ("supports", "resistances"),
    [
        ((41, 58, 77), (57, 74, 92)),
        ((57, 74, 92), (41, 58, 77)),
        ((0, 1, 2), (98, 99, 100)),
        ((98, 99, 100), (0, 1, 2)),
        ((40, 51, 51), (74, 75, 92)),
        ((30, 31, 90), (10, 55, 56)),
    ],
)
def test_unequal_bands_of_a_side_differ_visibly_in_the_png(
    count: int, supports: tuple[int, ...], resistances: tuple[int, ...]
) -> None:
    # @AC3
    candles = walk(800)
    last = candles[-1].close
    bands = [
        Band("support", last * (0.97 - 0.03 * i), last * (0.99 - 0.03 * i), s, True)
        for i, s in enumerate(supports)
    ] + [
        Band("resistance", last * (1.01 + 0.03 * i), last * (1.03 + 0.03 * i), s, True)
        for i, s in enumerate(resistances)
    ]
    price = build_figure(candles, count, AVERAGES, "Zones", bands).axes[0]
    fills = [
        tuple(round(part * 255) for part in p.get_facecolor()[:3])
        for p in price.patches
    ]
    png = draw_candlestick_chart(candles, count, AVERAGES, "Zones", bands)
    with Image.open(io.BytesIO(png)) as image:
        counted = cast(
            "list[tuple[int, tuple[int, int, int]]]",
            image.convert("RGB").getcolors(100_000),
        )
    for fill in fills:
        # The PNG holds the fill itself, at least as wide as the band's label.
        assert sum(n for n, color in counted if color == fill) > 1000, fill
    for (one, first), (other, second) in itertools.permutations(
        zip(bands, fills, strict=True), 2
    ):
        if one.side == other.side and one.strength > other.strength:
            assert sum(second) - sum(first) >= 40


def test_shades_follow_the_strength_a_step_apart() -> None:
    # @AC3
    assert band_shades([76, 30]) == [0.76, 0.3]
    assert band_shades([12, 10, 11]) == pytest.approx(
        [0.1 + 2 * SHADE_STEP, 0.1, 0.1 + SHADE_STEP]
    )
    # Strong zones make room below rather than grow ever darker.
    assert band_shades([71, 70, 72]) == pytest.approx(
        [1 - SHADE_STEP, 1 - 2 * SHADE_STEP, 1]
    )
    assert band_shades([100, 100, 99]) == pytest.approx([1, 1, 1 - SHADE_STEP])
    assert band_shades([50, 50]) == [0.5, 0.5]
    assert band_shades([0]) == [0]
    assert band_shades([]) == []


def test_the_axis_shows_every_band_within_reach() -> None:
    # @AC5
    candles = walk(400)
    plain = price_view(candles, 20, AVERAGES)
    above = Band("resistance", plain.high * 1.2, plain.high * 1.3, 60, True)
    below = Band("support", plain.low * 0.7, plain.low * 0.8, 60, True)
    view = price_view(candles, 20, AVERAGES, [below, above])
    assert view.low < below.low and view.high > above.high
    assert (view.drawn, view.off_chart) == ([below, above], [])
    price = build_figure(candles, 20, AVERAGES, "Zones", [below, above]).axes[0]
    assert price.get_ylim() == (view.low, view.high)


def test_a_band_beyond_reach_is_drawn_only_if_it_fits() -> None:
    # @AC5
    candles = walk(400)
    plain = price_view(candles, 120, AVERAGES)
    middle = (plain.low + plain.high) / 2
    fits = Band("support", middle, middle * 1.01, 60, False)
    half = Band("resistance", plain.high * 0.99, plain.high * 1.01, 60, False)
    view = price_view(candles, 120, AVERAGES, [fits, half])
    assert (view.low, view.high) == (plain.low, plain.high)
    assert (view.drawn, view.off_chart) == ([fits], [half])
    price = build_figure(candles, 120, AVERAGES, "Zones", [fits, half]).axes[0]
    assert len(price.patches) == 1


def test_a_chart_whose_only_band_is_off_it_is_the_chart_without_bands() -> None:
    # @AC5
    candles = walk(400)
    far = Band("resistance", 1e6, 1.1e6, 60, False)
    assert draw_candlestick_chart(candles, 120, AVERAGES, "T", [far]) == (
        draw_candlestick_chart(candles, 120, AVERAGES, "T")
    )


@pytest.mark.parametrize("count", [20, 60, 120, 250, 500])
def test_bands_keep_the_colors_and_the_size(count: int) -> None:
    # @AC7
    candles = walk(800)
    png = draw_candlestick_chart(candles, count, AVERAGES, "Walk", crowded(candles))
    assert len(png) < 60_000
    with Image.open(io.BytesIO(png)) as image:
        colors = [c for _, c in image.convert("RGB").getcolors(1000) or []]
    for wanted in [
        (255, 168, 14),
        (31, 119, 180),
        (0, 0, 0),
        (39, 166, 154),
        (240, 83, 79),
    ]:
        assert min(max(abs(a - b) for a, b in zip(wanted, c)) for c in colors) <= 5


@pytest.mark.parametrize("volume", [1e6, 0.0])
@pytest.mark.parametrize("count", [20, 500])
@pytest.mark.parametrize("scale", [1.0, 120.0])
def test_labels_stand_clear_to_the_right_of_the_last_candle(
    volume: float, count: int, scale: float
) -> None:
    # @AC4
    candles = [
        c._replace(
            open=c.open * scale,
            high=c.high * scale,
            low=c.low * scale,
            close=c.close * scale,
        )
        for c in walk(800, volume)
    ]
    bands = crowded(candles)
    figure = build_figure(candles, count, AVERAGES, "Zones", bands)
    price = figure.axes[0]
    figure.canvas.draw()
    *labels, session = price.texts
    assert [t.get_text() for t in labels] == [
        f"{b.side[0].upper()} {b.low:g}-{b.high:g} · {b.strength}" for b in bands
    ]
    assert session.get_text() == f"Zones as of {candles[-1].date.isoformat()}"
    boxes = [t.get_bbox_patch().get_window_extent() for t in labels]  # type: ignore[union-attr]
    last = price.transData.transform((count - 0.5, 0))[0]
    panel = price.get_window_extent()
    for box in boxes:
        assert last < box.x0 and box.x1 <= panel.x1
        assert panel.y0 <= box.y0 and box.y1 <= panel.y1
    boxes.sort(key=lambda box: box.y0)
    assert all(a.y1 <= b.y0 for a, b in itertools.pairwise(boxes))


def test_the_panels_keep_sharing_their_dates_with_bands() -> None:
    candles = walk(400)
    axes = build_figure(candles, 120, AVERAGES, "Zones", crowded(candles)).axes
    assert axes[0].get_xlim() == axes[2].get_xlim()


@pytest.mark.parametrize(
    ("centres", "expected"),
    [
        ([50.0, 20.0], [50.0, 20.0]),
        ([50.0, 52.0], [50.0, 60.0]),
        ([99.0, 98.0], [95.0, 85.0]),
        ([1.0, 2.0], [5.0, 15.0]),
        ([], []),
    ],
)
def test_labels_are_spread(centres: list[float], expected: list[float]) -> None:
    # @AC4
    assert spread_labels(centres, 10.0, 0.0, 100.0) == expected
