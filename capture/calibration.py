"""Locating ArUco fiducial markers in a photo and rectifying pixels to mm.

Print `generate_aruco_sheet.py`'s letter-size calibration sheet, place it
in frame, and `ArucoCalibration` detects its markers automatically to fit a
planar image-to-mm homography.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

# US Letter page dimensions (8.5 in x 11 in) shared with
# `generate_aruco_sheet.py`, so the printed sheet and `ArucoParameters`'
# default marker layout stay agreed on page size.
LETTER_WIDTH_MM = 215.9
LETTER_HEIGHT_MM = 279.4

# Defaults for the calibration sheet generate_aruco_sheet.py prints: one
# marker near each corner of a US Letter page. ArucoParameters defaults to
# this same layout, so a freshly printed sheet works with ArucoCalibration
# out of the box.
ARUCO_MARKER_SIZE_MM = 20.0
ARUCO_SHEET_MARGIN_MM = 15.0  # marker-edge-to-page-edge clearance


def DefaultArucoMarkerPositions(
    marker_size_mm: float = ARUCO_MARKER_SIZE_MM,
    page_width_mm: float = LETTER_WIDTH_MM,
    page_height_mm: float = LETTER_HEIGHT_MM,
    margin_mm: float = ARUCO_SHEET_MARGIN_MM,
) -> dict[int, tuple[float, float]]:
    """Marker IDs 0-3, one near each corner (top-left origin, y down),
    inset far enough from the page edge to survive typical printer
    margins. Matches the layout generate_aruco_sheet.py prints.
    """
    inset = margin_mm + marker_size_mm / 2
    return {
        0: (inset, inset),
        1: (page_width_mm - inset, inset),
        2: (page_width_mm - inset, page_height_mm - inset),
        3: (inset, page_height_mm - inset),
    }


@dataclass
class ArucoParameters:
    """User-configurable inputs for ArucoCalibration: the physical size of
    each printed marker, and the known real-world (mm) position of each
    marker's center on the calibration sheet, keyed by ArUco marker ID.
    Defaults to the layout generate_aruco_sheet.py prints; override
    `marker_positions_mm` to match a different printed layout.
    """

    marker_size_mm: float = ARUCO_MARKER_SIZE_MM
    marker_positions_mm: dict[int, tuple[float, float]] = field(default_factory=DefaultArucoMarkerPositions)


class ArucoCalibration:
    """Calibrates against ArUco fiducial markers printed at known
    real-world (mm) positions on a sheet.

    Every fiducial point lies on the same real-world plane (z=0), so the
    image-to-sheet mapping is exactly a planar homography - GetTransform()
    fits it directly via cv2.findHomography(image_points, object_points),
    with no camera model (intrinsics, pose) involved at all.
    """

    def __init__(self) -> None:
        self.parameters = ArucoParameters()
        self._dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self._detector = cv2.aruco.ArucoDetector(self._dictionary, cv2.aruco.DetectorParameters())
        self.detected_corners: dict[int, np.ndarray] = {}  # marker id -> (4, 2) pixel corners

    def Detect(self, image: cv2.typing.MatLike) -> None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)

        self.detected_corners = {}
        if ids is None:
            return
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            self.detected_corners[int(marker_id)] = marker_corners.reshape(4, 2).astype(np.float64)

    def GetTransform(self) -> cv2.typing.MatLike:
        """Fit a 3x3 planar homography mapping image pixels to the
        calibration sheet's real-world (mm) plane, from detected markers
        with known real-world positions. Apply as `T @ [x, y, 1]` followed
        by dividing the first two components by the third.
        """
        marker_positions = self.parameters.marker_positions_mm
        matched_ids = [marker_id for marker_id in self.detected_corners if marker_id in marker_positions]
        if not matched_ids:
            raise ValueError(
                "ArucoCalibration needs at least one detected marker with a "
                "known position in parameters.marker_positions_mm"
            )

        # cv2.aruco always returns a marker's 4 corners in the same order:
        # top-left, top-right, bottom-right, bottom-left of the marker's
        # own (decoded) orientation.
        half_size = self.parameters.marker_size_mm / 2
        corner_offsets = np.array(
            [
                [-half_size, -half_size],
                [half_size, -half_size],
                [half_size, half_size],
                [-half_size, half_size],
            ]
        )

        object_points = []
        image_points = []
        for marker_id in matched_ids:
            center_x, center_y = marker_positions[marker_id]
            for offset, pixel in zip(corner_offsets, self.detected_corners[marker_id]):
                object_points.append([center_x + offset[0], center_y + offset[1]])
                image_points.append(pixel)

        homography, _ = cv2.findHomography(
            np.array(image_points, dtype=np.float64),
            np.array(object_points, dtype=np.float64),
        )
        if homography is None:
            raise ValueError("ArucoCalibration: findHomography failed to converge")
        return homography.astype(np.float32)
