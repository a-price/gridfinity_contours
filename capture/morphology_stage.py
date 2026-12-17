from typing import Callable, Literal

from PyQt5.QtWidgets import QWidget

from capture.morphology import Morphology
from qt_utils.widgets import AddCheckBox, AddChoice, AddSlider, CreateGroupBox

# The checkbox and combo captions, named here rather than written inline,
# so anything that has to *find* one of these controls - a test, or the
# script that records the capture animation - does it by the same string
# the widget was built from rather than by a copy that can drift.
LATERAL_LABEL = "Lateral symmetry (left/right)"
LONGITUDINAL_LABEL = "Longitudinal symmetry (front/back)"
COMBINE_LABEL = "Symmetry Combine:"


class MorphologyStage:
    """Qt wiring for Morphology: debounced sliders controlling the closing
    radius and minimum surviving area, checkboxes for optional
    lateral/longitudinal symmetry and how to combine it (AND/OR) with the
    original mask, and the cleaned-up mask it produces from whatever mask
    is fed into it (e.g. a segmentation stage's output).
    """

    def __init__(self, morphology: Morphology | None = None) -> None:
        self.morphology = morphology or Morphology()
        self.mask = None

    def Run(self, mask_image) -> None:
        self.mask = None if mask_image is None else self.morphology.Apply(mask_image)

    def CreateWidget(self, on_change: Callable[[], None]) -> QWidget:
        widget, layout = CreateGroupBox("Mask Cleanup")

        def apply_closing_radius(value: int) -> None:
            self.morphology.parameters.closing_radius = value
            on_change()

        AddSlider(
            layout,
            "Closing Radius (px):",
            0,
            50,
            self.morphology.parameters.closing_radius,
            apply_closing_radius,
        )

        def apply_area(value: int) -> None:
            self.morphology.parameters.area = value
            on_change()

        AddSlider(
            layout,
            "Cleanup Min Area (px):",
            1,
            20000,
            self.morphology.parameters.area,
            apply_area,
        )

        def apply_lateral(checked: bool) -> None:
            self.morphology.parameters.symmetrize_lateral = checked
            on_change()

        AddCheckBox(layout, LATERAL_LABEL, self.morphology.parameters.symmetrize_lateral, apply_lateral)

        def apply_longitudinal(checked: bool) -> None:
            self.morphology.parameters.symmetrize_longitudinal = checked
            on_change()

        AddCheckBox(
            layout,
            LONGITUDINAL_LABEL,
            self.morphology.parameters.symmetrize_longitudinal,
            apply_longitudinal,
        )

        def apply_combine(text: Literal["and", "or"]) -> None:
            self.morphology.parameters.symmetry_combine = text
            on_change()

        options: tuple[Literal["and", "or"], ...] = ("and", "or")
        AddChoice(layout, COMBINE_LABEL, options, self.morphology.parameters.symmetry_combine, apply_combine)

        return widget
