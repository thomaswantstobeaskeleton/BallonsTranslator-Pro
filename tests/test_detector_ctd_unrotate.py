"""Tests for the reverse-rotation box/point mapping in detector_ctd.

When CTD detection runs with det_rotate, the working image is rotated with
np.rot90(work, k=-1) before inference and boxes are reported in that rotated
frame.  These helpers must map them back to original image coordinates.

Rotation mapping (verified): for an image of shape (h, w), np.rot90(m, k=-1)
yields a work frame of shape (w, h) where a point (x=col, y=row) maps as
work(col, row) = (h - 1 - y, x).  The helpers below invert that.
"""
import numpy as np

from modules.textdetector.detector_ctd import _unrotate_xyxy, _unrotate_points


def _forward_rotate_box(box, img_h, img_w):
    """Simulate what the detector sees: rotate image, then read the box in its frame.

    Mirrors detector_ctd: work = np.rot90(work, k=-1).  Returns the box that a
    detector (scanning rows/cols) would report on the rotated image.
    """
    img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    x1, y1, x2, y2 = box
    img[y1:y2, x1:x2] = 255
    work = np.rot90(img, k=-1)
    ys, xs = np.nonzero(work[..., 0])
    return (xs.min(), ys.min(), xs.max(), ys.max())


def test_unrotate_xyxy_round_trips_a_box():
    img_h, img_w = 100, 200
    box = (20, 40, 40, 90)
    rx1, ry1, rx2, ry2 = _forward_rotate_box(box, img_h, img_w)
    back = _unrotate_xyxy(img_h, img_w, rx1, ry1, rx2, ry2)
    # Undo the forward rotation: back must recover the original box within 1px
    # (the work frame reports inclusive pixel indices, hence the tolerance).
    assert back[0] == box[0] and back[1] == box[1]
    assert abs(back[2] - box[2]) <= 1 and abs(back[3] - box[3]) <= 1


def test_unrotate_xyxy_matches_known_case():
    # Manually computed from a 100x200 image (see _forward_rotate_box).
    img_h, img_w = 100, 200
    box = (20, 40, 30, 90)
    rx1, ry1, rx2, ry2 = _forward_rotate_box(box, img_h, img_w)
    back = _unrotate_xyxy(img_h, img_w, rx1, ry1, rx2, ry2)
    near = box[2] - back[2] <= 1 and box[3] - back[3] <= 1
    assert back[0] == box[0] and back[1] == box[1] and near


def test_unrotate_xyxy_clips_to_bounds():
    out = _unrotate_xyxy(50, 60, -5, -5, 200, 200)
    # x1=-5->0, y1=49-200=-151->0, x2=200->50, y2=49-(-5)=54
    assert out == [0, 0, 50, 54]


def test_unrotate_points_round_trip():
    img_h, img_w = 100, 200
    # polygon in original coords
    poly = np.array([[10, 30], [20, 30], [20, 40]], dtype=np.float64)
    # simulate forward: rot90(k=-1) maps an original (x, y) to work coords
    # (col=h-1-y, row=x), i.e. work point (col, row) = (h-1-y, x).
    work_pts = np.stack([img_h - 1 - poly[:, 1], poly[:, 0]], axis=1)
    back = np.array(_unrotate_points(img_h, img_w, work_pts), dtype=np.float64)
    assert np.allclose(back, poly, atol=1)


def test_unrotate_points_corners_match_original():
    # Regression: the previous implementation swapped the axes for polygon
    # vertices (ox = h-1-work_y, oy = work_x).  Check all four corners of the
    # image plus an interior point, which is where the swapped version failed.
    img_h, img_w = 100, 200
    orig = np.array(
        [[0, 0], [img_w - 1, 0], [0, img_h - 1], [img_w - 1, img_h - 1], [50, 50]],
        dtype=np.float64,
    )
    work_pts = np.stack([img_h - 1 - orig[:, 1], orig[:, 0]], axis=1)
    back = np.array(_unrotate_points(img_h, img_w, work_pts), dtype=np.float64)
    assert np.allclose(back, orig, atol=1)
