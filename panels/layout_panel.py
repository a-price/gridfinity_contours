"""Qt wiring for the packer.

Explicit trigger only, like SvgExportStage. Packing takes seconds, and
the panel's controls are exactly the kind a person drags - wiring them to
rerun on change would freeze the window on every tick of the seed box.
`on_change` here therefore means "the user pressed Pack", not "a
parameter moved".
"""

from typing import Callable

import numpy as np
from PyQt5.QtWidgets import QLabel, QPushButton, QWidget

from layout.loading import BuildParts
from layout.packer import Pack, PackResult, Progress
from layout.parameters import LayoutParameters
from layout.part import Part
from layout.preview import WriteLayoutPdf, WriteLayoutSvg
from layout.render import DEFAULT_PIXELS_PER_MM, RenderLayout
from layout.solid import WriteScad
from panels.controls import AddLayoutParameters
from qt_utils.widgets import CreateGroupBox

# What `Export` writes, in the order it writes them. Named here because a
# caller offering a filename has to strip exactly what gets appended, and
# a second hardcoded copy of this list is how the two drift apart.
EXPORT_EXTENSIONS = (".svg", ".pdf", ".scad")


class LayoutPanel:
    """Packs the rectified contours into the smallest Gridfinity bin that
    holds them, and renders the result for the image view.

    Holds a `LayoutParameters` directly rather than wrapping an algorithm
    object, since packing is a function rather than a stateful thing to
    configure.
    """

    def __init__(self, parameters: LayoutParameters | None = None) -> None:
        self.parameters = parameters or LayoutParameters()
        self.result: PackResult | None = None
        self.parts: dict[int, Part] = {}
        self._status_label: QLabel | None = None
        self._pack_button: QPushButton | None = None
        self._cancel_button: QPushButton | None = None

    def Run(
        self,
        contours: dict[int, np.ndarray],
        progress: Callable[[Progress], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        """Pack `contours` (real-world mm, e.g. from RectifyContours).

        Touches no widgets, so it is safe to call from a worker thread -
        which is how the window runs it. Progress arrives through the
        callback rather than being written to the status label here,
        because a label written from the wrong thread is undefined
        behavior in Qt, not merely bad practice.
        """
        self.Clear()
        if not contours:
            # Packed nothing, having tried nothing - which Summary tells
            # apart from never having been asked.
            self.result = PackResult(None, [])
            return

        self.parts = BuildParts(contours, self.parameters)
        self.result = Pack(self.parts, self.parameters, progress=progress, cancelled=cancelled)

    def Clear(self) -> None:
        """Drop the current layout, so the image view goes back to showing
        the photo.
        """
        self.result = None
        self.parts = {}

    @property
    def layout(self):
        """The solved layout, or None if nothing has packed."""
        return self.result.layout if self.result else None

    def Render(self, pixels_per_mm: float = DEFAULT_PIXELS_PER_MM) -> np.ndarray | None:
        """The current layout as a BGR image, or None if there is nothing
        to show.
        """
        layout = self.layout
        return None if layout is None else RenderLayout(layout, self.parts, pixels_per_mm)

    def Export(self, basename: str) -> list[str]:
        """Write the layout as one file per `EXPORT_EXTENSIONS`, returning
        what was written.

        Lives here rather than in the window because the writers need both
        the layout and the parts it placed, and this is what holds them.
        """
        layout = self.layout
        if layout is None:
            raise ValueError("nothing packed to export")

        svg, pdf, scad = (f"{basename}{extension}" for extension in EXPORT_EXTENSIONS)
        WriteLayoutSvg(svg, layout, self.parts)
        WriteLayoutPdf(pdf, layout, self.parts)
        WriteScad(scad, layout, self.parts, pocket_offset=self.parameters.pocket_offset)
        return [svg, pdf, scad]

    def Summary(self) -> str:
        """One line for the panel: what was packed, or why nothing was.

        A failure names the last thing tried rather than saying only "no
        layout" - "every size up to the cap was too small" and "the search ran
        out of attempts" call for completely different responses from the
        user, and the packer already distinguishes them.

        The single source of truth for the panel's text, including the
        cases where there is no result at all: a status the label held but
        this did not would resurface as the wrong message the moment the
        widget was rebuilt.
        """
        if self.result is None:
            return "Layout: nothing packed yet"

        layout = self.result.layout
        if layout is None:
            attempts = self.result.attempts
            if not attempts:
                return "Layout: no contours selected"
            if self.result.cancelled:
                # Deliberately not phrased as a failure: nothing was
                # learned about whether these parts fit.
                return f"Layout: cancelled after {len(attempts)} sizes"
            reason = attempts[-1].detail
            return f"Layout: no fit up to {self.parameters.max_grid}x{self.parameters.max_grid} - {reason}"

        n, m = layout.grid
        summary = f"Layout: {len(self.parts)} parts in {n}x{m} ({layout.cells} cells)"
        if self.result.skipped:
            smaller = ", ".join(f"{a.grid[0]}x{a.grid[1]}" for a in self.result.skipped)
            summary += f"\n{smaller} was not ruled out - a tighter packing may exist"
        return summary

    def SetStatus(self, text: str) -> None:
        """Put arbitrary text in the panel - progress, while a pack runs.

        Called from the main thread only; the window marshals the worker's
        progress onto it through a signal.
        """
        if self._status_label is not None:
            self._status_label.setText(text)

    def RefreshStatus(self) -> None:
        """Put the current state back in the panel, once progress text has
        served its purpose.
        """
        self.SetStatus(self.Summary())

    def SetBusy(self, busy: bool) -> None:
        """Swap the panel between "can start a pack" and "can stop one"."""
        if self._pack_button is not None:
            self._pack_button.setEnabled(not busy)
        if self._cancel_button is not None:
            self._cancel_button.setEnabled(busy)

    def CreateWidget(self, on_change: Callable[[], None], on_cancel: Callable[[], None] | None = None) -> QWidget:
        widget, layout = CreateGroupBox("Layout")

        AddLayoutParameters(layout, lambda: self.parameters, max_grid_label="Max Grid Size (cells per side):")

        # The only thing that triggers a pack. Parameter edits deliberately
        # do not call on_change - see the module docstring.
        self._pack_button = QPushButton("Pack")
        self._pack_button.clicked.connect(on_change)
        layout.addWidget(self._pack_button)

        # Only useful to a host that runs the pack somewhere it can be
        # interrupted, so it stays hidden unless one is offered.
        self._cancel_button = QPushButton("Cancel")
        self._cancel_button.setEnabled(False)
        if on_cancel is None:
            self._cancel_button.setVisible(False)
        else:
            self._cancel_button.clicked.connect(on_cancel)
        layout.addWidget(self._cancel_button)

        self._status_label = QLabel(self.Summary())
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        return widget
