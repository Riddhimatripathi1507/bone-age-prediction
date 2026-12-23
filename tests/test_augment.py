import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boneage import augment as au


def circles(n=8, size=256):
    image = np.full((size, size), 51, np.uint8)
    cv2.circle(image, (size // 2, size // 2), size // 5, 204, -1)
    return torch.from_numpy(image).float().div(255).expand(n, 1, size, size).clone(), torch.full((n,), 0.2)


def test_no_change_when_settings_are_neutral():
    images, pads = circles()
    n = len(images)
    out = au.move_and_rotate(images, pads, torch.zeros(n), torch.ones(n), torch.zeros(n, 2), torch.zeros(n, dtype=bool))
    assert torch.allclose(out, images, atol=1e-4)


def test_circle_stays_round_and_corners_match_background():
    images, pads = circles()
    n = len(images)
    out = au.move_and_rotate(images, pads, torch.linspace(-15, 15, n), torch.linspace(0.9, 1.1, n),
                             torch.zeros(n, 2), torch.arange(n) % 2 == 0)
    for image in out[:, 0]:
        ys, xs = torch.nonzero(image > 0.5, as_tuple=True)
        assert abs((xs.max() - xs.min()) - (ys.max() - ys.min())) <= 1
        assert abs(image[0, 0] - 0.2) < 1e-3


def test_flip_mirrors_left_and_right():
    images = torch.rand(2, 1, 64, 64)
    out = au.move_and_rotate(images, torch.zeros(2), torch.zeros(2), torch.ones(2), torch.zeros(2, 2),
                             torch.ones(2, dtype=bool))
    assert torch.allclose(out, images.flip(-1), atol=1e-4)


def test_augment_is_repeatable_and_in_range():
    images, pads = circles()
    a = au.augment(images, pads, torch.Generator().manual_seed(1))
    b = au.augment(images, pads, torch.Generator().manual_seed(1))
    assert torch.equal(a, b) and a.min() >= 0 and a.max() <= 1 and not torch.equal(a[0], a[1])
    assert au.to_model_input(a).shape == (8, 3, 256, 256)
