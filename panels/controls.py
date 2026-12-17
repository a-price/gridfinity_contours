"""Shared control groups and layout-parameter widgets for the planner windows.

Lives in `panels/` rather than `qt_utils/` because these components know
about project concepts — contours, `ReadContours`, `LayoutParameters`, and
clearance summaries — whereas `qt_utils/` stays a domain-free leaf.
"""

import os
from typing import Callable

import numpy as np
from PyQt5.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from layout.loading import ReadContours
from layout.parameters import ROTATIONS, LayoutParameters
from qt_utils.widgets import AddChoice, AddSpinBox

CONTOUR_FILE_FILTER = "Contours (*.json *.svg);;Contour dumps (*.json);;SVG files (*.svg)"


def ClearanceSummary(parameters: LayoutParameters) -> str:
    """One-line summary showing pocket offset alongside the printable
    divider and wall clearances it sits beside.
    """
    return (
        f"→ pockets cut {parameters.pocket_offset:.2f}mm oversize, then "
        f"{parameters.c_pair:.2f}mm dividers and {parameters.c_wall:.2f}mm walls"
    )


def AddLayoutParameters(
    layout: QVBoxLayout,
    get_parameters: Callable[[], LayoutParameters],
    *,
    max_grid_label: str = "Max Grid Size (cells per side):",
) -> Callable[[], None]:
    """Attach the shared `LayoutParameters` controls (pocket offset with
    live clearance summary, max grid/bin size, rotation mode, and seed) to
    `layout`, returning a `Refresh()` callback that syncs the controls back
    to `get_parameters()` after the parameters object is replaced (e.g. on
    session load).
    """
    initial = get_parameters()
    clearances = QLabel(ClearanceSummary(initial))

    # The offset no longer drives the clearances - it grows the pocket
    # itself, and what is left between two pockets is divider. Still worth
    # showing all three together: the offset is the number a user turns,
    # and the two it sits alongside are what decide whether the result prints.
    def apply_offset(value: float) -> None:
        params = get_parameters()
        params.pocket_offset = value
        clearances.setText(ClearanceSummary(params))

    offset_spin = AddSpinBox(
        layout,
        "Pocket Offset (how much larger than the object):",
        0.0,
        10.0,
        initial.pocket_offset,
        apply_offset,
        suffix=" mm",
    )
    layout.addWidget(clearances)

    def apply_max_grid(value: float) -> None:
        get_parameters().max_grid = int(value)

    max_grid_spin = AddSpinBox(layout, max_grid_label, 1, 12, initial.max_grid, apply_max_grid, decimals=0)

    def apply_rotation(value: str) -> None:
        get_parameters().rotation = value

    rotation_combo = AddChoice(
        layout,
        "Rotation (how freely parts may turn in a bin):",
        ROTATIONS,
        initial.rotation,
        apply_rotation,
    )

    def apply_seed(value: float) -> None:
        get_parameters().seed = int(value)

    seed_spin = AddSpinBox(
        layout,
        "Seed (a different one is a different attempt):",
        0,
        9999,
        initial.seed,
        apply_seed,
        decimals=0,
    )

    def refresh() -> None:
        params = get_parameters()
        controls = (offset_spin, max_grid_spin, rotation_combo, seed_spin)
        for control in controls:
            control.blockSignals(True)
        try:
            offset_spin.setValue(params.pocket_offset)
            max_grid_spin.setValue(params.max_grid)
            rotation_combo.setCurrentText(params.rotation)
            seed_spin.setValue(params.seed)
            clearances.setText(ClearanceSummary(params))
        finally:
            for control in controls:
                control.blockSignals(False)

    return refresh


class ContourSourceGroup(QGroupBox):
    """The "Contours" group box shared by the three planner windows:
    additive file loading, Clear, and a loaded-files summary.

    New contour IDs always advance past `max(self.contours, default=-1) + 1`
    so appending after a resumed session with non-contiguous IDs never
    collides with an existing part.
    """

    def __init__(
        self,
        on_load: Callable[[], None],
        on_clear: Callable[[], None],
        *,
        extra_widget: QWidget | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Contours", parent)
        self.contours: dict[int, np.ndarray] = {}
        self.sources: list[str] = []
        self._on_load = on_load
        self._on_clear = on_clear

        layout = QVBoxLayout(self)

        add_button = QPushButton("Add Contour Files...")
        add_button.clicked.connect(self.Browse)
        layout.addWidget(add_button)

        clear_button = QPushButton("Clear")
        clear_button.clicked.connect(self.Clear)
        layout.addWidget(clear_button)

        if extra_widget is not None:
            layout.addWidget(extra_widget)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.UpdateLabel()

    def Load(self, paths: list[str]) -> bool:
        """Add every contour in `paths` to what is already loaded."""
        if not paths:
            return False

        try:
            loaded = ReadContours(paths)
        except (OSError, ValueError) as error:
            self.status_label.setText(f"Could not load: {error}")
            return False

        next_id = max(self.contours, default=-1) + 1
        for points in loaded.values():
            self.contours[next_id] = points
            next_id += 1
        self.sources.extend(paths)

        self.UpdateLabel()
        self._on_load()
        return True

    def Browse(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add Contour Files", "", CONTOUR_FILE_FILTER)
        self.Load(list(paths))

    def Clear(self) -> None:
        self.contours = {}
        self.sources = []
        self.UpdateLabel()
        self._on_clear()

    def Replace(self, contours: dict[int, np.ndarray], sources: list[str]) -> None:
        """Replace the loaded contours wholesale (e.g. when loading a saved
        session) without firing `on_load`.
        """
        self.contours = dict(contours)
        self.sources = list(sources)
        self.UpdateLabel()

    def UpdateLabel(self) -> None:
        if not self.contours:
            self.status_label.setText("No contours loaded.")
            return
        names = ", ".join(os.path.basename(path) for path in self.sources)
        self.status_label.setText(f"{len(self.contours)} contours from {len(self.sources)} file(s):\n{names}")
