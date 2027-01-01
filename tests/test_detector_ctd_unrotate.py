"""Inverse rotation must preserve NumPy slices as well as individual pixels."""
import numpy as np
import pytest

from modules.textdetector.detector_ctd import _unrotate_points, _unrotate_xyxy


@pytest.mark.parametrize("shape,box", [
    ((50, 160), (130, 3, 160, 47)),
    ((160, 50), (0, 112, 30, 160)),
    ((3, 7), (0, 0, 7, 3)),
    ((75, 60), (59, 74, 60, 75)),
])
def test_unrotate_box_and_polygon(shape, box):
    image = np.zeros(shape, dtype=np.uint8)
    x1, y1, x2, y2 = box
    image[y1:y2, x1:x2] = 1
    ys, xs = np.nonzero(np.rot90(image, k=-1))
    back = _unrotate_xyxy(*shape, xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    assert back == list(box)
    pts = np.column_stack((xs, ys))
    actual = _unrotate_points(*shape, pts)
    assert sorted(actual) == sorted(np.argwhere(image)[:, ::-1].tolist())


def test_unrotate_clips_both_axes():
    assert _unrotate_xyxy(50, 60, -5, -5, 200, 200) == [0, 0, 60, 50]
    assert _unrotate_points(50, 60, np.array([[-5, -9], [90, 99]])) == [[0, 49], [59, 0]]
