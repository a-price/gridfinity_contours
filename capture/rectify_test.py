import cv2
import numpy as np

from capture.calibration import LETTER_HEIGHT_MM, LETTER_WIDTH_MM
from capture.rectify import RectifyContours


def test_rectify_contours_applies_homography_and_handles_edge_shapes():
    """Rectifies OpenCV-shaped (N, 1, 2) contours through a non-affine
    perspective homography (including single-point, empty-point, and empty-dict
    edge cases) without mutating inputs, and preserves contour IDs.
    """
    world_corners = np.array(
        [
            [0.0, 0.0],
            [LETTER_WIDTH_MM, 0.0],
            [LETTER_WIDTH_MM, LETTER_HEIGHT_MM],
            [0.0, LETTER_HEIGHT_MM],
        ],
        dtype=np.float32,
    )
    image_corners = np.array([[300, 200], [1600, 220], [1700, 2200], [150, 2100]], dtype=np.float32)
    world_to_image = cv2.getPerspectiveTransform(world_corners, image_corners)
    image_to_world = cv2.getPerspectiveTransform(image_corners, world_corners).astype(np.float32)

    world_rect = np.array([[50.0, 60.0], [160.0, 60.0], [160.0, 210.0], [50.0, 210.0]], dtype=np.float32)
    pixel_rect = cv2.perspectiveTransform(world_rect.reshape(-1, 1, 2), world_to_image)
    single_world = np.array([[100.0, 120.0]], dtype=np.float32)
    single_pixel = cv2.perspectiveTransform(single_world.reshape(-1, 1, 2), world_to_image)
    empty_contour = np.empty((0, 1, 2), dtype=np.float32)

    pixel_rect_before = pixel_rect.copy()
    rectified = RectifyContours(image_to_world, {2: pixel_rect, 7: single_pixel, 9: empty_contour})

    assert set(rectified) == {2, 7, 9}
    assert rectified[2].shape == (4, 2)
    assert rectified[2].dtype == np.float64
    assert np.allclose(rectified[2], world_rect, atol=1e-2)
    assert rectified[7].shape == (1, 2)
    assert np.allclose(rectified[7], single_world, atol=1e-2)
    assert rectified[9].shape == (0, 2)
    assert np.array_equal(pixel_rect, pixel_rect_before)
    assert RectifyContours(image_to_world, {}) == {}
