import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boneage import explore as ex


def test_padding_keeps_a_circle_round_and_every_pixel():
    image = np.zeros((200, 120), np.uint8)
    cv2.circle(image, (60, 100), 40, 255, -1)
    square = ex.pad_to_square(image, 0)
    assert square.shape == (200, 200)
    ys, xs = np.nonzero(square)
    assert np.ptp(xs) == np.ptp(ys) == 80
    assert np.array_equal(square[:, 40:160], image)


def test_odd_and_landscape_sizes_become_square():
    for shape in [(101, 50), (50, 101), (7, 7)]:
        assert len(set(ex.pad_to_square(np.zeros(shape, np.uint8), 0).shape)) == 1


def test_background_matches_gray_but_ignores_white_border():
    gray = np.full((200, 100), 80, np.uint8)
    assert ex.padding_values(gray) == {"black": 0, "edge": 80, "background": 80}
    framed = np.full((200, 100), 10, np.uint8)
    framed[:, :6] = framed[:, -6:] = 255
    assert ex.padding_values(framed) == {"black": 0, "edge": 255, "background": 10}
