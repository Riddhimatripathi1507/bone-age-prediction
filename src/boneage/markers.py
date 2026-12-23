"""Find letter markers on a preprocessed X-ray, and cover them without touching the hand."""
from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]


def hand_mask(image: np.ndarray) -> np.ndarray:
    """The largest bright, thick object. If that is the whole film sheet, look again inside the sheet."""
    smooth = cv2.GaussianBlur(image, (0, 0), 3)
    inside = np.ones(image.shape, bool)
    best = np.zeros(image.shape, bool)
    for _ in range(3):
        level, _ = cv2.threshold(smooth[inside].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        low = smooth[inside].min()
        bright = ((smooth > low + (level - low) * 0.8) & inside).astype(np.uint8)
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
        if count < 2:
            break
        pick = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        best = labels == pick
        full = stats[pick, cv2.CC_STAT_AREA] / (stats[pick, cv2.CC_STAT_WIDTH] * stats[pick, cv2.CC_STAT_HEIGHT])
        if full < 0.75:
            break
        inside = cv2.erode(best.astype(np.uint8), np.ones((21, 21), np.uint8), borderValue=0) > 0
        if inside.sum() < 1000:
            break
    return best


def find_markers(image: np.ndarray, margin: int = 6) -> list[Box]:
    """Boxes (x0, y0, x1, y1) around small, sharp, bright objects that stand apart from the hand."""
    size = image.shape[0]
    near_hand = cv2.dilate(hand_mask(image).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    detail = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, np.ones((31, 31), np.uint8))
    limit = float(np.clip(0.25 * np.ptp(np.percentile(image, [1, 99.5])), 20, 60))
    sharp = ((detail > limit) & ~near_hand).astype(np.uint8)
    edges = np.hypot(cv2.Sobel(image, cv2.CV_32F, 1, 0), cv2.Sobel(image, cv2.CV_32F, 0, 1)) / 4
    joined = cv2.dilate(sharp, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    boxes = []
    for i in range(1, count):
        x, y, w, h = stats[i, :4]
        part = (labels[y:y + h, x:x + w] == i) & (sharp[y:y + h, x:x + w] > 0)
        ys, xs = np.nonzero(part)
        width, height = np.ptp(xs) + 1, np.ptp(ys) + 1
        crisp = np.percentile(edges[y:y + h, x:x + w][part], 75)      # soft fingertips have weak edges
        if (len(xs) < 25 or min(width, height) < 6 or max(width, height) > 0.3 * size
                or len(xs) < 0.12 * width * height or crisp < 0.55 * limit):
            continue
        x0, y0 = x + xs.min(), y + ys.min()
        boxes.append((max(0, x0 - margin), max(0, y0 - margin),
                      min(size, x0 + width + margin), min(size, y0 + height + margin)))
    return [tuple(int(v) for v in box) for box in boxes]


def cover(image: np.ndarray, boxes: list[Box]) -> np.ndarray:
    """Fill each box with the typical brightness just around it. Returns a copy; the original is not changed."""
    out = image.copy()
    for x0, y0, x1, y1 in boxes:
        ring = np.zeros(image.shape, bool)
        ring[max(0, y0 - 5):y1 + 5, max(0, x0 - 5):x1 + 5] = True
        ring[y0:y1, x0:x1] = False
        out[y0:y1, x0:x1] = np.median(image[ring])
    return out


def move_boxes(image: np.ndarray, boxes: list[Box], where: str, rng: np.random.Generator, tries: int = 300) -> list[Box] | None:
    """Same-size boxes at a random place: empty 'background', or the 'hand'. None if they do not fit."""
    hand = hand_mask(image)
    if where == "background":
        blocked = cv2.dilate(hand.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        for x0, y0, x1, y1 in boxes:
            blocked[y0:y1, x0:x1] = True
    moved, size = [], image.shape[0]
    for x0, y0, x1, y1 in boxes:
        width, height = x1 - x0, y1 - y0
        for _ in range(tries):
            x, y = int(rng.integers(0, size - width + 1)), int(rng.integers(0, size - height + 1))
            spot = (slice(y, y + height), slice(x, x + width))
            if (where == "background" and not blocked[spot].any()) or (where == "hand" and hand[spot].mean() > 0.9):
                moved.append((x, y, x + width, y + height))
                break
        else:
            return None
    return moved


def marker_only(image: np.ndarray, boxes: list[Box], pad: int) -> np.ndarray:
    """A blank picture that keeps nothing but the marker."""
    out = np.full_like(image, pad)
    for x0, y0, x1, y1 in boxes:
        out[y0:y1, x0:x1] = image[y0:y1, x0:x1]
    return out
