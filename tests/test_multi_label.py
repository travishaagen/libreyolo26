"""Several labels on one box: `multi_label` of the detection loss, and what feeds it."""

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("timm")

from ly26.augment import copy_paste
from ly26.config import config_to_cli_args, load_config
from ly26.core import DetectionLoss, join_shared_boxes, parse_args

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CLASSES = 6
A, B, C = [8.0, 8.0, 40.0, 40.0], [60.0, 50.0, 110.0, 100.0], [20.0, 70.0, 50.0, 120.0]


def predictions(seed=0, images=2, size=128):
    """Raw distances and class logits of the three levels."""
    numbers = torch.Generator().manual_seed(seed)
    sides = [size // stride for stride in (8, 16, 32)]
    boxes = [(torch.rand(images, 4, n, n, generator=numbers) * 2 + 0.5).requires_grad_() for n in sides]
    return boxes, [(torch.randn(images, CLASSES, n, n, generator=numbers) - 2).requires_grad_() for n in sides]


def targets(*images):
    """Padded boxes, labels and mask from a list of (box, label) for each image."""
    rows = max(1, *(len(image) for image in images))
    boxes, labels = torch.zeros(len(images), rows, 4), torch.zeros(len(images), rows, 1, dtype=torch.long)
    mask = torch.zeros(len(images), rows, 1, dtype=torch.bool)
    for i, image in enumerate(images):
        for j, (box, label) in enumerate(image):
            boxes[i, j], labels[i, j, 0], mask[i, j, 0] = torch.tensor(box), label, True
    return boxes, labels, mask


def test_annotations_with_the_same_box_are_one_object():
    row, objects, adds_label = join_shared_boxes(*targets([(A, 2), (B, 1), (A, 0), (A, 2)], [(A, 3)]))
    assert row[0].tolist() == [0, 1, 0, 0]
    assert objects[..., 0].tolist() == [[True, True, False, False], [True, False, False, False]]
    assert adds_label.tolist() == [[True, True, True, False], [True, False, False, False]]  # label 2 is there twice


@pytest.mark.parametrize("small_p3_conflict", [False, True])
@pytest.mark.parametrize("images", [[[(A, 0), (B, 3)], [(C, 5)]], [[(A, 2)], []], [[], []]])
def test_one_label_per_box_trains_as_before(images, small_p3_conflict):
    results = []
    for multi_label in (False, True):
        raw = predictions()
        loss = DetectionLoss(CLASSES, small_p3_conflict=small_p3_conflict, multi_label=multi_label)
        total, parts = loss(raw, *targets(*images))
        total.backward()
        results.append([total, *parts, *(x.grad for level in raw for x in level)])
    for before, after in zip(*results):
        assert torch.equal(before, after)


def test_batch_without_annotations():
    empty = torch.zeros(2, 0, 4), torch.zeros(2, 0, 1, dtype=torch.long), torch.zeros(2, 0, 1, dtype=torch.bool)
    before, after = (DetectionLoss(CLASSES, multi_label=m)(predictions(), *empty)[0] for m in (False, True))
    assert torch.equal(before, after)


def positive_cells(raw):
    """Which labels a step of gradient descent raises, for every cell where it raises one."""
    raised = torch.cat([x.grad.flatten(2) for x in raw[1]], dim=2)[0].T < 0
    return [set(row.nonzero().flatten().tolist()) for row in raised if row.any()]


@pytest.mark.parametrize("images_in_batch", [1, 9])  # the assignment works in parts from 5 images on
def test_every_label_is_raised_on_the_cells_of_its_object(images_in_batch):
    objects = [(A, 0), (B, 1), (A, 4)] + [([0.0, 0.0, 1.0 + i, 2.0], 5) for i in range(200 if images_in_batch > 1 else 0)]
    raw = predictions(images=images_in_batch)
    DetectionLoss(CLASSES, multi_label=True)(raw, *targets(*[objects] * images_in_batch))[0].backward()
    cells = [labels for labels in positive_cells(raw) if labels != {5}]
    assert {frozenset(labels) for labels in cells} == {frozenset({0, 4}), frozenset({1})}


def test_repeated_annotation_counts_once():
    once, twice = (
        DetectionLoss(CLASSES, multi_label=True)(predictions(), *targets(image, []))[0]
        for image in ([(A, 0), (A, 4)], [(A, 0), (A, 4), (A, 0)])
    )
    assert torch.equal(once, twice)


def learned(multi_label):
    """Trains free predictions on two objects with two labels each. Returns the labels of every cell that has any."""
    boxes, scores = predictions(images=1)
    truth = targets([(A, 0), (A, 4), (B, 1), (B, 4)])
    optimizer = torch.optim.Adam([*boxes, *scores], lr=0.05)
    loss = DetectionLoss(CLASSES, multi_label=multi_label)
    for _ in range(300):
        optimizer.zero_grad()
        loss((boxes, scores), *truth)[0].backward()
        optimizer.step()
    probs = torch.cat([x.flatten(2) for x in scores], dim=2)[0].T.sigmoid()
    return [set((row > 0.5).nonzero().flatten().tolist()) for row in probs if row.max() > 0.5]


def test_cells_learn_all_labels_of_their_object():
    assert {frozenset(labels) for labels in learned(True)} == {frozenset({0, 4}), frozenset({1, 4})}
    # Without it, the labels of a box compete for its cells, and no cell learns both
    assert all(len(labels) == 1 for labels in learned(False))


@pytest.mark.parametrize("smallest_first", [False, True])
def test_copy_paste_keeps_the_labels_of_an_object_together(smallest_first):
    def outline(x1, y1, x2, y2):
        return [np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])]

    boxes = np.float32([A, B, A, C])
    donor = np.full((128, 128, 3), 200, np.uint8), boxes, np.arange(4), [outline(*box) for box in boxes]
    image = np.zeros((128, 128, 3), np.uint8)
    seen = set()
    for seed in range(40):
        *_, labels, _, count = copy_paste(
            image, np.zeros((0, 4), np.float32), np.zeros(0, np.int64), [], donor,
            rng=random.Random(seed), smallest_first=smallest_first, shared_boxes=True,
        )
        assert count == len(labels)
        assert (0 in labels) == (2 in labels)
        seen.add(frozenset(labels.tolist()))
    assert len(seen) > 2


def test_option(monkeypatch):
    cfg = load_config(CONFIGS / "det/n.yaml", overrides=["multi_label=true"])
    monkeypatch.setattr(sys, "argv", ["ly26", *config_to_cli_args(cfg)])
    assert parse_args().multi_label
    assert "--multi-label" not in config_to_cli_args(load_config(CONFIGS / "det/n.yaml"))


@pytest.mark.parametrize("other", [["--task", "seg"], ["--cls-loss", "vfl"]])
def test_unsupported_options(monkeypatch, capsys, other):
    monkeypatch.setattr(sys, "argv", ["ly26", "--multi-label", *other])
    with pytest.raises(SystemExit):
        parse_args()
    assert "--multi-label supports" in capsys.readouterr().err
    with pytest.raises(ValueError, match="multi_label"):
        DetectionLoss(CLASSES, cls_loss="vfl", multi_label=True)
