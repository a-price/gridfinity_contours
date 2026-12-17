"""Tests for the shared widget and pixmap helpers.

The first test module these helpers have had. Sliders and spin boxes were
always exercised through whatever builds them - the capture stages build
the sliders, the panels build the spin boxes, and `layout_panel_test`
drives every `QDoubleSpinBox` in its panel - and that stayed adequate
because neither helper has behaviour a caller cannot reach.

`AddChoice` does: it refuses a default that is not among its options,
and no caller can ask for one. Covering it from here rather than leaving
it untested is the reason this file exists; the untested history of the
other two is noted rather than backfilled, since a real panel driving the
real widget is the better test where it works.
"""

import numpy as np
import pytest
from PyQt5.QtCore import QSize
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import QComboBox

from qt_utils.widgets import AddChoice, BgrToPixmap, CreateGroupBox


def test_a_choice_starts_on_the_given_default(qapp):
    _, layout = CreateGroupBox("Test")
    combo = AddChoice(layout, "Mode:", ("a", "b", "c"), "b")

    assert isinstance(combo, QComboBox)
    assert combo.currentText() == "b"


def test_a_choice_offers_every_option_in_order(qapp):
    _, layout = CreateGroupBox("Test")
    combo = AddChoice(layout, "Mode:", ("a", "b", "c"), "a")

    assert [combo.itemText(index) for index in range(combo.count())] == ["a", "b", "c"]


def test_choosing_reports_the_text_rather_than_the_index(qapp):
    """An index would make every caller re-look-up what it meant, and a
    reordered option list would silently change what a saved setting
    selects.
    """
    _, layout = CreateGroupBox("Test")
    chosen: list[str] = []
    combo = AddChoice(layout, "Mode:", ("a", "b", "c"), "a", chosen.append)

    combo.setCurrentText("c")

    assert chosen == ["c"]


def test_a_default_outside_the_options_is_refused(qapp):
    """Qt would select nothing and display the first option, so the control
    would read as "a" while the parameter it edits still held something
    else - a control silently disagreeing with the thing it controls.
    """
    _, layout = CreateGroupBox("Test")
    with pytest.raises(ValueError, match="is not one of"):
        AddChoice(layout, "Mode:", ("a", "b"), "z")


def test_a_choice_without_a_callback_is_still_usable(qapp):
    """The read-only case: some panels want the box to show a setting
    without wiring an edit to it, and connecting nothing must not raise.
    """
    _, layout = CreateGroupBox("Test")
    combo = AddChoice(layout, "Mode:", ("a", "b"), "a")

    combo.setCurrentText("b")

    assert combo.currentText() == "b"


def test_bgr_to_pixmap_swaps_channels_owns_buffer_and_scales_when_requested(qapp):
    # Pure BGR blue=(10, 20, 230) -> RGB (230, 20, 10); test a non-contiguous view too.
    backing = np.zeros((20, 40, 3), dtype=np.uint8)
    backing[:, :] = (10, 20, 230)
    non_contiguous = backing[::2, ::2]  # (10, 20, 3), non-contiguous

    pixmap = BgrToPixmap(non_contiguous)
    # Mutating the input afterwards must not corrupt the returned pixmap.
    backing[:] = 0

    assert not pixmap.isNull()
    assert (pixmap.width(), pixmap.height()) == (20, 10)
    pixel = QColor(pixmap.toImage().pixel(5, 5))
    assert (pixel.red(), pixel.green(), pixel.blue()) == (230, 20, 10)

    scaled = BgrToPixmap(np.full((100, 200, 3), 128, dtype=np.uint8), QSize(50, 50))
    assert (scaled.width(), scaled.height()) == (50, 25), "aspect ratio preserved inside target size"

    assert BgrToPixmap(np.zeros((0, 10, 3), dtype=np.uint8)).isNull()
    assert not BgrToPixmap(np.full((10, 20, 3), 128, dtype=np.uint8), QSize(0, 0)).isNull()
    with pytest.raises(ValueError, match="3-channel BGR"):
        BgrToPixmap(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        BgrToPixmap(np.zeros((10, 10, 3), dtype=np.float32))
