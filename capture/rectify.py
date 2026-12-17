import cv2
import numpy as np


def RectifyContours(
    transform: cv2.typing.MatLike,
    simplified_contours: dict[int, cv2.typing.MatLike],
) -> dict[int, np.ndarray]:
    """Apply a 3x3 homogeneous transform (see ArucoCalibration.GetTransform)
    to a dict of simplified contours, returning real-world (mm) coordinates.
    """
    rectified: dict[int, np.ndarray] = {}
    for i, contour in simplified_contours.items():
        points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
        homogeneous = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
        transformed = (transform @ homogeneous.T).T
        # Perspective divide: a no-op for a simple affine/identity matrix
        # (whose bottom row is [0, 0, 1], so the third column is always 1),
        # but required for a true perspective homography.
        rectified[i] = transformed[:, :2] / transformed[:, 2:3]
    return rectified
