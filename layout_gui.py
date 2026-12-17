"""Packing contours into a Gridfinity bin, interactively.

    layout_gui.py test_data/*.svg

Deliberately separate from silhouette_gui.py. That tool captures *one* photo:
one segmentation, one calibration, one set of clicks. Packing wants many
objects, and in practice they arrive from many sessions - the three spoon
fixtures in test_data are three separate captures. A Pack button inside
the capture window could only ever pack what happened to be in the current
frame.

So this window starts where that one leaves off: it loads the contour
dumps and SVGs those sessions wrote, accumulates them, and packs the
collection. The two may eventually meet under a common entry point, but
that workflow is not understood well enough yet to design for.
"""

import argparse
import logging
import os
import sys

import numpy as np
from PyQt5.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QCloseEvent, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from panels.controls import ContourSourceGroup
from panels.layout_panel import EXPORT_EXTENSIONS, LayoutPanel
from qt_utils.widgets import BgrToPixmap, CreateGroupBox, FixQtOpenCvPluginPath

FixQtOpenCvPluginPath()


class PackWorker(QThread):
    """Runs a pack off the UI thread.

    Worth the thread rather than pumping the event loop between restarts:
    pumping re-enters every widget mid-computation, so the panel has to be
    disabled to stay safe, and the window still cannot repaint or resize.
    The packer touches no Qt and shares nothing but the panel it was handed,
    which the main thread agrees not to read until `finished` arrives.
    """

    progressed = pyqtSignal(object)  # packer.Progress

    def __init__(self, panel: LayoutPanel, contours: dict[int, np.ndarray], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._panel = panel
        self._contours = contours
        self._cancelled = False
        self.error: Exception | None = None

    def Cancel(self) -> None:
        """Ask the search to stop at its next restart.

        A plain flag rather than a lock: one thread only ever writes it and
        one only ever reads it, and a poll that misses by one restart costs
        a fraction of a second.
        """
        self._cancelled = True

    def run(self) -> None:
        try:
            self._panel.Run(self._contours, progress=self.progressed.emit, cancelled=lambda: self._cancelled)
        except Exception as error:
            logging.exception("PackWorker task failed")
            self.error = error


class LayoutGui(QMainWindow):
    """Load contours from several capture sessions, pack them, print the
    result.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Gridfinity Layout")
        self.setGeometry(100, 100, 1100, 700)

        self.layout_panel = LayoutPanel()

        # No `Pipeline` here, unlike the capture window. Its stages run
        # downstream targets as soon as the stage returns, which is exactly
        # wrong for work that finishes on another thread - "display" would
        # fire while the pack was still going. The finished signal is what
        # sequences this instead.
        self._worker: PackWorker | None = None

        self.init_ui()

    @property
    def contours(self) -> dict[int, np.ndarray]:
        return self.source_group.contours

    def init_ui(self) -> None:
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)

        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Held so a running pack can freeze the things that would change
        # what it is packing, or export a result that does not exist yet.
        # The Layout box itself stays live - that is where Cancel is.
        self.source_group = ContourSourceGroup(
            on_load=self._OnContoursChanged,
            on_clear=self._OnContoursChanged,
        )
        control_layout.addWidget(self.source_group)

        # Packing runs on the Pack button inside this group box, never on a
        # parameter edit - see LayoutPanel.
        control_layout.addWidget(self.layout_panel.CreateWidget(on_change=self.pack, on_cancel=self.cancel_pack))

        self.export_group = self._CreateExportWidget()
        control_layout.addWidget(self.export_group)
        control_layout.addStretch(1)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #2b2b2b;")
        # A QLabel holding a pixmap asks for the pixmap's own size, which
        # would keep the window from shrinking once a layout is drawn.
        # `update_display` scales to whatever room it is given, so it needs
        # none of its own.
        self.image_label.setMinimumSize(1, 1)

        layout.addWidget(control_panel, stretch=1)
        layout.addWidget(self.image_label, stretch=3)

    def _CreateExportWidget(self) -> QWidget:
        widget, layout = CreateGroupBox("Export")

        row = QHBoxLayout()
        self.export_edit = QLineEdit("layout")
        row.addWidget(self.export_edit)

        browse_button = QPushButton("Browse...")
        browse_button.clicked.connect(self.browse_for_export)
        row.addWidget(browse_button)
        layout.addLayout(row)

        # Named from what the panel actually writes, so adding a format
        # cannot leave the button advertising the old set.
        self.export_button = QPushButton("Export " + " + ".join(e.lstrip(".").upper() for e in EXPORT_EXTENSIONS))
        self.export_button.clicked.connect(self.export_layout)
        layout.addWidget(self.export_button)

        self.export_label = QLabel("Nothing exported yet.")
        self.export_label.setWordWrap(True)
        layout.addWidget(self.export_label)

        return widget

    # ------------------------------------------------------------- loading

    def load_contours(self, paths: list[str]) -> None:
        """Add every contour in `paths` to what is already loaded."""
        self.source_group.Load(paths)

    def _OnContoursChanged(self) -> None:
        # Anything already packed described the old set.
        self.layout_panel.Clear()
        self.update_display()

    # ------------------------------------------------------------- packing

    def pack(self) -> None:
        """Start a pack on a worker thread. Returns immediately."""
        if self._worker is not None:
            return

        # A snapshot, so loading more contours mid-pack cannot change the
        # set underneath the search.
        contours = dict(self.contours)
        worker = PackWorker(self.layout_panel, contours, parent=self)
        worker.progressed.connect(self._OnProgress)
        # Teardown runs on QThread.finished so even an unhandled exception or
        # BaseException cannot wedge `_worker`, and the thread has already
        # exited by the time this slot runs.
        worker.finished.connect(lambda: self._FinishPack(worker))
        self._worker = worker
        self.layout_panel.SetBusy(True)
        self.layout_panel.SetStatus(f"Layout: packing {len(contours)} contours...")
        self._SetSourcesEditable(False)
        worker.start()

    def cancel_pack(self) -> None:
        worker = self._worker
        if worker is not None:
            worker.Cancel()
            self.layout_panel.SetStatus("Layout: stopping...")

    def _OnProgress(self, progress) -> None:
        self.layout_panel.SetStatus(f"Layout: packing... {progress}")

    def _FinishPack(self, worker: PackWorker) -> None:
        if self._worker is worker:
            self._worker = None
        worker.deleteLater()
        self.layout_panel.SetBusy(False)
        self._SetSourcesEditable(True)
        if worker.error is None:
            self.layout_panel.RefreshStatus()
        else:
            self.layout_panel.SetStatus(f"Layout: failed - {worker.error}")
        self.update_display()

    def _SetSourcesEditable(self, editable: bool) -> None:
        self.source_group.setEnabled(editable)
        self.export_group.setEnabled(editable)

    def WaitForPack(self, timeout_ms: int = 120000) -> None:
        """Block until any running pack has finished and its signals have
        been delivered.

        Needed on the way out - a QThread still running when its window is
        destroyed terminates the process - and it is how a test drives an
        asynchronous pack without an event loop of its own.
        """
        worker = self._worker
        if worker is None:
            return
        worker.wait(timeout_ms)
        QApplication.processEvents()

    # Parameter named `a0` to match PyQt5's own stub, which declares it
    # that way - anything else reads as an incompatible override.
    def closeEvent(self, a0: QCloseEvent | None) -> None:
        """Stop and join any running pack before the window goes away.

        A QThread still running when its object is destroyed terminates the
        process, so this is not merely tidy.
        """
        self.cancel_pack()
        self.WaitForPack()
        super().closeEvent(a0)

    # ------------------------------------------------------------- display

    def update_display(self) -> None:
        image = self.layout_panel.Render()
        if image is None:
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("Load contours, then press Pack.")
            return

        self.image_label.setPixmap(BgrToPixmap(image, self.image_label.size()))

    # -------------------------------------------------------------- export

    def browse_for_export(self) -> None:
        """Choose the *basename* the export writes all its formats under.

        A save dialog naturally offers a filename, so whatever extension
        comes back has to come off again - the panel appends its own, and
        picking `layout.scad` would otherwise write `layout.scad.scad`.
        """
        pattern = " ".join(f"*{extension}" for extension in EXPORT_EXTENSIONS)
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Layout", self.export_edit.text(), f"Layout files ({pattern})"
        )
        if path:
            base, extension = os.path.splitext(path)
            self.export_edit.setText(base if extension.lower() in EXPORT_EXTENSIONS else path)

    def export_layout(self) -> None:
        try:
            written = self.layout_panel.Export(self.export_edit.text())
        except (OSError, ValueError) as error:
            self.export_label.setText(f"Could not export: {error}")
            return
        self.export_label.setText("Wrote " + ", ".join(os.path.basename(path) for path in written))


def main() -> None:
    # QApplication strips any Qt-specific flags out of sys.argv in place,
    # so parse our own arguments from what's left.
    app = QApplication(sys.argv)

    parser = argparse.ArgumentParser(description="Pack captured contours into a Gridfinity bin.")
    parser.add_argument("inputs", nargs="*", metavar="FILE", help="contour dumps (.json) or SVGs to load at launch")
    args = parser.parse_args(sys.argv[1:])

    window = LayoutGui()
    window.show()
    if args.inputs:
        window.load_contours([os.path.abspath(os.path.expanduser(path)) for path in args.inputs])
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
