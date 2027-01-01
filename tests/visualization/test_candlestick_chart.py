import io
import random
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pytest
import talib
from PIL import Image

from fartt.data import Candle
from fartt.visualization.candlestick_chart import (
    build_figure,
    chart_title,
    draw_candlestick_chart,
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
        colors = [c for _, c in image.convert("RGB").getcolors(100) or []]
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
