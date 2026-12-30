"""Image mixing for detection training: mosaic tiles, box cutting and copy-paste.

Images are uint8 [H, W, 3], labels int64 [N]. Boxes are float32 [N, 4], x1 y1 x2 y2, in continuous
pixel coordinates: a box over exactly the first pixel is 0 0 1 1. Polygons have one entry per box,
a list of outlines. Each is a float32 [K, 2] array of points, and the object is their union.
"""

import random
from itertools import compress
from types import ModuleType

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None  # only copy_paste needs it

Polygons = list[list[np.ndarray]]


def mosaic_tile(
    slot: int, point: tuple[int, int], tile_size: tuple[int, int], canvas_size: tuple[int, int]
) -> tuple[tuple[int, int, int, int], tuple[int, int]]:
    """Place one of the four images of a mosaic (Bochkovskiy et al., "YOLOv4", arXiv 2004.10934).

    The images meet at `point`: slot 0 is up left of it, 1 up right, 2 down left, 3 down right.
    Returns the canvas rectangle the tile fills and the shift from tile to canvas coordinates.
    """
    if slot not in range(4):
        raise ValueError(f"slot must be 0, 1, 2 or 3, not {slot}")
    down, right = divmod(slot, 2)
    (px, py), (width, height), (canvas_width, canvas_height) = point, tile_size, canvas_size
    dx = px if right else px - width
    dy = py if down else py - height
    x1, y1 = max(dx, 0), max(dy, 0)
    x2, y2 = min(dx + width, canvas_width), min(dy + height, canvas_height)
    return (x1, y1, x2, y2), (dx, dy)


def cut_boxes(
    boxes: np.ndarray,
    window: tuple[float, float, float, float],
    min_side: float,
    min_visible: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Limit boxes to `window` and drop those with too little left.

    A box stays if both sides are still at least `min_side` pixels and at least the fraction
    `min_visible` of its area is left. Returns the boxes that stay and their indices in the input.
    """
    boxes = boxes.astype(np.float64)  # in float32, 0.3 * 100 is more than 30
    low, high = np.maximum(boxes[:, :2], window[:2]), np.minimum(boxes[:, 2:], window[2:])
    size, rest = boxes[:, 2:] - boxes[:, :2], high - low
    keep = (size > 0).all(axis=1) & (rest >= min_side).all(axis=1)
    keep &= rest.prod(axis=1) >= min_visible * size.prod(axis=1)
    kept = np.flatnonzero(keep)
    return np.concatenate((low, high), axis=1)[kept].astype(np.float32), kept


def copy_paste(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    polygons: Polygons,
    donor: tuple[np.ndarray, np.ndarray, np.ndarray, Polygons],
    *,
    rng: random.Random | ModuleType = random,
    flip_prob: float = 0.5,
    scale_range: tuple[float, float] = (0.8, 1.25),
    smallest_first: bool = False,
    shared_boxes: bool = False,
    moved: float = 10.0,
    min_left: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Polygons, int]:
    """Copy random objects of another image, the donor, onto this one.

    The method is Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method for
    Instance Segmentation", CVPR 2021, arXiv 2012.07177. The choice of objects and the rule for
    hidden ones are adapted from the authors' code in tensorflow/tpu (Copyright 2019 The
    TensorFlow Authors, Apache-2.0), changed to work on outlines instead of full masks.

    The donor is mirrored, resized and placed as a whole, so its objects keep their arrangement.
    `smallest_first` pastes the objects with the smallest boxes instead of random ones.
    With `shared_boxes`, annotations of the donor with exactly the same box are the labels of one
    object: all of them are pasted, or none.

    An old box follows what is left of its object on every side that is off by more than `moved`
    pixels. The object goes if nothing is left, or if a side is off and at most `min_left` pixels
    are left. Outlines of old objects are not cut.

    Returns the image, boxes, labels and polygons, with the pasted objects last, and their number.
    """
    donor_image, donor_boxes, donor_labels, donor_polygons = donor
    height, width = image.shape[:2]

    candidates = [i for i, outlines in enumerate(donor_polygons) if outlines]
    count = rng.randint(0, len(candidates))
    if smallest_first:
        sizes = np.prod(donor_boxes[:, 2:] - donor_boxes[:, :2], axis=1)
        chosen = sorted(candidates, key=lambda i: sizes[i])[:count]
    else:
        chosen = rng.sample(candidates, count)
    if shared_boxes and chosen:
        same = (donor_boxes[:, None] == donor_boxes[chosen]).all(axis=2).any(axis=1)
        chosen += [i for i in candidates if same[i] and i not in chosen]

    mirror = rng.random() < flip_prob
    scale = rng.uniform(*scale_range)
    donor_height, donor_width = scale * donor_image.shape[0], scale * donor_image.shape[1]
    # The free space is negative if the donor is larger than the image. int() rounds it towards 0,
    # so the donor does not stick out, or leave the image uncovered, by a fraction of a pixel.
    left = rng.randint(*sorted((0, int(width - donor_width))))
    top = rng.randint(*sorted((0, int(height - donor_height))))
    # A donor point x, y goes to x * sx + dx, y * scale + top.
    sx, dx = (-scale, left + donor_width) if mirror else (scale, left)
    # Outlines may reach outside the donor, but there are no pixels to copy there.
    window = (
        max(left, 0),
        max(top, 0),
        min(round(left + donor_width), width),
        min(round(top + donor_height), height),
    )

    mixed = image.copy()
    covered = np.zeros((height, width), np.uint8)
    pasted, new_boxes, new_polygons = [], [], []
    for i in chosen:
        outlines = [np.float32(points * (sx, scale) + (dx, top)) for points in donor_polygons[i]]
        x1, y1, x2, y2 = _area(outlines, *window)
        mask = _draw(outlines, x1, y1, x2, y2)
        x, y, w, h = cv2.boundingRect(mask)
        if w < 2 or h < 2:
            continue
        # The same move for cv2, where whole coordinates are pixel centres.
        matrix = np.array([[sx, 0, dx - x1 + (sx - 1) / 2], [0, scale, top - y1 + (scale - 1) / 2]])
        size = x2 - x1, y2 - y1
        patch = cv2.warpAffine(donor_image, matrix, size, borderMode=cv2.BORDER_REPLICATE)
        cv2.copyTo(patch, mask, mixed[y1:y2, x1:x2])
        covered[y1:y2, x1:x2] |= mask
        pasted.append(i)
        new_boxes.append((x1 + x, y1 + y, x1 + x + w, y1 + y + h))
        new_polygons.append(outlines)
    if not pasted:
        return image, boxes, labels, polygons, 0

    boxes, keep = _hide(boxes, polygons, covered, moved, min_left)
    boxes = np.concatenate((boxes[keep], np.float32(new_boxes)))
    labels = np.concatenate((labels[keep], donor_labels[pasted]))
    return mixed, boxes, labels, [*compress(polygons, keep), *new_polygons], len(pasted)


def _hide(
    boxes: np.ndarray, polygons: Polygons, covered: np.ndarray, moved: float, min_left: int
) -> tuple[np.ndarray, np.ndarray]:
    """Take the covered pixels away from every object. Returns the new boxes and which ones stay."""
    boxes, keep = boxes.copy(), np.ones(len(boxes), bool)
    height, width = covered.shape
    for i, box in enumerate(boxes):
        outlines = polygons[i] or [box[[[0, 1], [2, 1], [2, 3], [0, 3]]]]
        x1, y1, x2, y2 = _area(outlines, 0, 0, width, height)
        cover = covered[y1:y2, x1:x2]
        if not cv2.countNonZero(cover):
            continue
        mask = _draw(outlines, x1, y1, x2, y2)
        rest = cv2.subtract(mask, cover)
        count = cv2.countNonZero(rest)
        if count == cv2.countNonZero(mask):  # none of its own pixels are covered
            continue
        x, y, w, h = cv2.boundingRect(rest)
        now = np.array((x1 + x, y1 + y, x1 + x + w, y1 + y + h))
        off = np.abs(now - box) > moved
        box[off] = now[off]
        keep[i] = count > min_left or (count > 0 and not off.any())
    return boxes, keep


def _area(
    outlines: list[np.ndarray], left: int, top: int, right: int, bottom: int
) -> tuple[int, int, int, int]:
    """Whole pixels around an object, limited to a window. At least one, so that cv2 can draw."""
    x, y, w, h = cv2.boundingRect(np.concatenate(outlines))
    x1, y1 = max(x, left), max(y, top)
    x2, y2 = min(x + w, right), min(y + h, bottom)
    return x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)


def _draw(outlines: list[np.ndarray], x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Mask of the pixels in an area whose centre is inside one of the outlines."""
    # fillPoly also fills the pixels its border runs through. At twice the size, whole coordinates
    # are even positions and pixel centres odd ones, so a border at a whole coordinate adds none.
    double = np.zeros((2 * (y2 - y1), 2 * (x2 - x1)), np.uint8)
    for points in outlines:
        cv2.fillPoly(double, [np.rint(2 * (points - (x1, y1))).astype(np.int32)], 1)
    return np.ascontiguousarray(double[1::2, 1::2])
