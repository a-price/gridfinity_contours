from typing import Callable

import cv2
import numpy as np
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtWidgets import QLabel, QWidget

from qt_utils.click_recorder import ClickRecorder, ClickRecorderParameters
from qt_utils.widgets import CreateGroupBox, CreateSlider
from capture.pipeline import Stage
from capture.segmenter import Segmenter, SegmenterLike

# SAM2's processor typically ranks 3 mask hypotheses per click set (0 =
# highest predicted IoU); the slider range is fixed to that rather than
# discovered at runtime.
_MAX_MASK_HYPOTHESIS_INDEX = 2


def _KeepClickedComponents(mask: np.ndarray, seed_points: list) -> np.ndarray:
    """Keeps only the connected component(s) of `mask` that contain at
    least one of `seed_points` (image (x, y) coordinates), discarding any
    other disjoint blob a SAM mask hypothesis may have produced elsewhere
    in the image. Falls back to the unmodified mask if no seed point
    landed on foreground.
    """
    height, width = mask.shape[:2]
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)

    seed_labels = {int(labels[y, x]) for x, y in seed_points if 0 <= x < width and 0 <= y < height and mask[y, x]}
    seed_labels.discard(0)  # label 0 is background
    if not seed_labels:
        return mask

    return np.isin(labels, list(seed_labels))


class SegmenterStage(Stage):
    """Qt wiring for a Segmenter.

    What the user configures here is mostly not a control panel but a set
    of positive/negative click points, so instead of building a widget for
    those this stage attaches a click handler to the shared image view.
    Each click is already a discrete, complete action (unlike a slider
    drag), so it triggers `on_change` directly - no settling delay needed.
    The two settings that *are* dials get a small panel via CreateWidget,
    and they belong to two different objects: the erase radius to the
    ClickRecorder, the mask hypothesis index to the Segmenter.
    """

    def __init__(self, segmenter: SegmenterLike | None = None) -> None:
        self.segmenter: SegmenterLike = segmenter or Segmenter()
        self.click_recorder_parameters = ClickRecorderParameters()
        self.click_recorder: ClickRecorder | None = None
        self.mask: np.ndarray | None = None
        self._on_change: Callable[[], None] | None = None
        # Raw hypotheses from the last Segment() call, keyed by the image
        # object and prompt coordinates/labels so switching hypothesis index
        # selects from the already-computed masks without re-running SAM2.
        # Keying on image identity assumes callers replace rather than mutate
        # `image` in place (true for SVGGui, which also re-attaches on
        # every load).
        self._cached_image = None
        self._cached_prompt: tuple[tuple[tuple[int, int], ...], tuple[int, ...]] | None = None
        self._cached_masks: np.ndarray | None = None

    def _ClearCache(self) -> None:
        self._cached_image = None
        self._cached_prompt = None
        self._cached_masks = None

    def AttachToImageWidget(
        self,
        image_widget: QLabel,
        image_shape: tuple,
        on_change: Callable[[], None],
    ) -> None:
        """Start tracking clicks on `image_widget` as segmentation points."""
        self.click_recorder = ClickRecorder(image_widget, image_shape, self.click_recorder_parameters)
        self._on_change = on_change
        self._ClearCache()

    def OnClick(self, ev: QMouseEvent | None) -> None:
        if self.click_recorder is None:
            return
        self.click_recorder.OnClick(ev)
        if self._on_change is not None:
            self._on_change()

    def Run(self, image) -> None:
        if self.click_recorder is None or not self.click_recorder.image_points:
            self.mask = None
            self._ClearCache()
            return

        prompt = (
            tuple((point[0], point[1]) for point in self.click_recorder.image_points),
            tuple(self.click_recorder.image_labels),
        )
        if self._cached_masks is None or self._cached_image is not image or self._cached_prompt != prompt:
            input_points = [[self.click_recorder.image_points]]
            input_labels = [[self.click_recorder.image_labels]]
            self._cached_masks = self.segmenter.Segment(image, input_points, input_labels)
            self._cached_image = image
            self._cached_prompt = prompt

        masks = self._cached_masks
        hypothesis_index = min(self.segmenter.parameters.mask_hypothesis_index, masks.shape[1] - 1)
        mask = masks[0, hypothesis_index].astype(bool)

        positive_points = [
            point
            for point, label in zip(self.click_recorder.image_points, self.click_recorder.image_labels)
            if label == 1
        ]
        self.mask = _KeepClickedComponents(mask, positive_points) if positive_points else mask

    def CreateWidget(self, on_change: Callable[[], None]) -> QWidget:
        widget, layout = CreateGroupBox("Segmentation")

        def apply_erase_radius(value):
            # Only affects future middle-clicks, not the current mask - no
            # need to rerun the pipeline.
            self.click_recorder_parameters.erase_radius = value

        erase_slider = CreateSlider(
            "Click Erase Radius (px):",
            1,
            50,
            int(self.click_recorder_parameters.erase_radius),
            apply_erase_radius,
        )
        layout.addLayout(erase_slider["layout"])

        def apply_mask_hypothesis(value):
            self.segmenter.parameters.mask_hypothesis_index = value
            on_change()

        hypothesis_slider = CreateSlider(
            "SAM Mask Hypothesis:",
            0,
            _MAX_MASK_HYPOTHESIS_INDEX,
            self.segmenter.parameters.mask_hypothesis_index,
            apply_mask_hypothesis,
        )
        layout.addLayout(hypothesis_slider["layout"])

        return widget
