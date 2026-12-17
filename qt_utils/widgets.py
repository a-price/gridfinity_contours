"""Labeled controls and image helpers, built the same way everywhere.

Three of the controls exist because a Qt widget's *natural* signal is the
wrong one to act on. A slider passes through every value on the way to the
one meant, and a spin box can be read half-typed - so both hold their
callback until the edit settles. A combo box and a check box have no
intermediate state, so both report immediately. Getting that wrong does not
look like a bug; it looks like the application being slow, because every
intermediate value re-runs whatever the control drives.

Each `Add*` helper attaches directly to a parent layout and returns the
concrete Qt widget, so callers stay statically typed without unwrapping a
wrapper widget or an untyped dictionary.
"""

import os
from typing import Callable, Sequence, cast

import numpy as np
from PyQt5.QtCore import QLibraryInfo, QSize, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QLabel,
    QSlider,
    QVBoxLayout,
)


def FixQtOpenCvPluginPath() -> None:
    """Point Qt's platform-plugin search path at PyQt5's own copy.

    OpenCV bundles its own (usually older) Qt plugins, and having both
    installed can leave `QT_QPA_PLATFORM_PLUGIN_PATH` pointing at the wrong
    one - which crashes plugin loading at startup with a version mismatch.
    Every Qt entry point in this project hits it, so it is fixed once here
    rather than separately in each.

    Call this before constructing a `QApplication` - Qt reads the
    environment variable when it loads the platform plugin, not later.
    """
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.location(QLibraryInfo.PluginsPath)


def CreateGroupBox(title: str) -> tuple[QGroupBox, QVBoxLayout]:
    """A titled QGroupBox with an empty QVBoxLayout, ready for a
    `CreateWidget` to add its controls into - keeps every capture stage's
    and every panel's controls grouped and labeled the same way, without
    the window having to know each one's display title. Returns both,
    since QWidget.layout() gives back an Optional, insufficiently-specific
    QLayout.
    """
    group = QGroupBox(title)
    layout = QVBoxLayout(group)
    return group, layout


def AddSlider(
    layout: QBoxLayout,
    label_text: str,
    min_val: int,
    max_val: int,
    default_val: int,
    on_settle: Callable[[int], None] | None = None,
) -> QSlider:
    """Attach a labeled horizontal slider to `layout` and return it.

    The label tracks every tick, while `on_settle` fires only when the user
    releases the slider rather than on every intermediate drag tick.
    """
    label = QLabel(f"{label_text} {default_val}")
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setMinimum(min_val)
    slider.setMaximum(max_val)
    slider.setValue(default_val)

    def update_label(value: int) -> None:
        label.setText(f"{label_text} {value}")

    slider.valueChanged.connect(update_label)
    if on_settle is not None:
        slider.sliderReleased.connect(lambda: on_settle(slider.value()))

    layout.addWidget(label)
    layout.addWidget(slider)
    return slider


def AddSpinBox(
    layout: QBoxLayout,
    label_text: str,
    min_val: float,
    max_val: float,
    default_val: float,
    on_settle: Callable[[float], None] | None = None,
    decimals: int = 2,
    suffix: str = "",
) -> QDoubleSpinBox:
    """Attach a labeled double spin box to `layout` and return it.

    Calls `on_settle` when editing finishes (Enter pressed or focus lost),
    not on every keystroke.
    """
    label = QLabel(label_text)
    spin_box = QDoubleSpinBox()
    spin_box.setRange(min_val, max_val)
    spin_box.setDecimals(decimals)
    spin_box.setValue(default_val)
    if suffix:
        spin_box.setSuffix(suffix)

    if on_settle is not None:
        spin_box.editingFinished.connect(lambda: on_settle(spin_box.value()))

    layout.addWidget(label)
    layout.addWidget(spin_box)
    return spin_box


def AddChoice[T: str](
    layout: QBoxLayout,
    label_text: str,
    options: Sequence[T],
    default: T,
    on_change: Callable[[T], None] | None = None,
) -> QComboBox:
    """Attach a labeled combo box over a fixed set of strings to `layout`
    and return it.

    No settling to wait for, unlike sliders and spin boxes: a combo box has
    no intermediate state to suppress, so a selection is already the answer.

    `default` must be one of `options`. A value that is not there would
    otherwise select nothing, and the box would read as the first option
    while the parameter it edits still held something else - a control
    silently disagreeing with the thing it controls.
    """
    option_list = list(options)
    if default not in option_list:
        raise ValueError(f"default {default!r} is not one of {option_list}")

    label = QLabel(label_text)
    combo = QComboBox()
    combo.addItems(option_list)
    combo.setCurrentIndex(option_list.index(default))

    if on_change is not None:
        combo.currentTextChanged.connect(lambda text: on_change(cast(T, text)))

    layout.addWidget(label)
    layout.addWidget(combo)
    return combo


def AddCheckBox(
    layout: QBoxLayout,
    label_text: str,
    default: bool = False,
    on_change: Callable[[bool], None] | None = None,
) -> QCheckBox:
    """Attach a check box to `layout` and return it.

    Sets `default` before connecting `on_change`, so initial construction
    never triggers a spurious change callback.
    """
    checkbox = QCheckBox(label_text)
    checkbox.setChecked(default)
    if on_change is not None:
        checkbox.toggled.connect(on_change)
    layout.addWidget(checkbox)
    return checkbox


def BgrToPixmap(image: np.ndarray, target_size: QSize | None = None) -> QPixmap:
    """Convert an `(H, W, 3)` uint8 BGR array to a `QPixmap`, optionally
    scaled smoothly to fit inside `target_size` while preserving aspect ratio.

    Copies into a contiguous RGB `bytes` buffer held alive across
    `QPixmap.fromImage`, so the returned pixmap owns its pixels completely
    and does not alias `image` (or a temporary buffer).
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected a 3-channel BGR image, got shape {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"expected uint8 BGR image, got dtype {image.dtype}")

    height, width, _ = image.shape
    if height == 0 or width == 0:
        return QPixmap()

    data = image[:, :, ::-1].tobytes()
    q_image = QImage(data, width, height, 3 * width, QImage.Format.Format_RGB888)
    pixmap = QPixmap.fromImage(q_image)

    if target_size is not None and not target_size.isEmpty():
        pixmap = pixmap.scaled(
            target_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    return pixmap
