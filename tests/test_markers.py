import cv2
import numpy as np

from boneage.markers import cover, find_markers, hand_mask, marker_only, move_boxes


def fake_xray():
    image = np.full((512, 512), 15, np.uint8)
    cv2.ellipse(image, (300, 300), (90, 150), 0, 0, 360, 140, -1)
    image = cv2.GaussianBlur(image, (0, 0), 4)
    cv2.putText(image, "L", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, 250, 6)
    return image


def test_finds_the_letter_and_not_the_hand():
    image = fake_xray()
    boxes = find_markers(image)
    assert len(boxes) == 1
    x0, y0, x1, y1 = boxes[0]
    ys, xs = np.nonzero(image > 200)                    # only the letter is this bright
    assert x0 <= xs.min() and xs.max() < x1 and y0 <= ys.min() and ys.max() < y1
    assert (x1 - x0) * (y1 - y0) < 6000


def test_cover_hides_the_letter_and_changes_nothing_else():
    image = fake_xray()
    before, boxes = image.copy(), find_markers(image)
    covered = cover(image, boxes)
    x0, y0, x1, y1 = boxes[0]
    assert covered[y0:y1, x0:x1].max() < 30 and find_markers(covered) == []
    assert np.array_equal(image, before)
    outside = np.ones(image.shape, bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(covered[outside], image[outside])


def test_comparison_boxes_land_where_they_should():
    image, rng = fake_xray(), np.random.default_rng(0)
    boxes, hand = find_markers(image), hand_mask(image)
    (x0, y0, x1, y1), = move_boxes(image, boxes, "hand", rng)
    assert hand[y0:y1, x0:x1].mean() > 0.9
    (x0, y0, x1, y1), = move_boxes(image, boxes, "background", rng)
    assert not hand[y0:y1, x0:x1].any()


def test_marker_only_removes_the_hand():
    image = fake_xray()
    alone = marker_only(image, find_markers(image), 15)
    assert alone[300, 300] == 15 and alone.max() == 250
