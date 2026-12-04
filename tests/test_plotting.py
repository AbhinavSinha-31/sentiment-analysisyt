from __future__ import annotations

import matplotlib.pyplot as plt
import pytest

from commentscope.analysis import plotting


@pytest.mark.parametrize("height", [2.0, 2.6, 6.0])
def test_caption_sits_below_axis_label(height):
    plotting.apply_style()
    fig, ax = plt.subplots(figsize=(6, height))
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("Number of tweets")
    plotting.add_caption(fig, "Figure X. Caption text.")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    caption = fig.texts[-1].get_window_extent(renderer)
    xlabel = ax.xaxis.label.get_window_extent(renderer)
    assert caption.y1 < xlabel.y0  # pixel coords: caption top is below label bottom
    plt.close(fig)


def test_save_figure_writes_png_and_closes(tmp_path):
    fig, ax = plt.subplots()
    ax.bar(["a"], [1])
    n_before = len(plt.get_fignums())
    out = plotting.save_figure(fig, tmp_path / "sub" / "f.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(plt.get_fignums()) == n_before - 1


def test_palettes_cover_all_classes_and_splits():
    assert set(plotting.SENTIMENT_COLORS) == set(plotting.SENTIMENT_ORDER)
    assert set(plotting.SPLIT_COLORS) == set(plotting.SPLIT_ORDER)
    assert len(set(plotting.SPLIT_COLORS.values())) == 3
