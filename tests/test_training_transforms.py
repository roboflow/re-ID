# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""``build_train_transform``: augmentation around the inference crop pipeline."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import CenterCrop, Compose, RandomApply, RandomErasing, RandomHorizontalFlip, v2

from reid import ReIDPreprocessing
from reid.training.transforms import build_train_transform


def test_no_augmentations_gives_the_inference_pipeline() -> None:
    preprocessing = ReIDPreprocessing(input_size=(64, 32))
    crop = Image.fromarray(np.random.default_rng(0).integers(0, 256, (80, 40, 3), dtype=np.uint8))

    train_tensor = build_train_transform(preprocessing, ())(crop)

    assert torch.equal(train_tensor, preprocessing.build_crop_transform()(crop))


@pytest.mark.parametrize(
    "augmentation",
    [
        pytest.param(RandomErasing(p=1.0), id="transforms"),
        pytest.param(v2.RandomErasing(p=1.0), id="transforms.v2"),
        pytest.param(Compose([RandomApply([RandomErasing(p=1.0)], p=1.0)]), id="compose-random-apply"),
        pytest.param(v2.RandomApply([v2.Compose([v2.RandomErasing(p=1.0)])], p=1.0), id="v2-random-apply-compose"),
        pytest.param(torch.nn.Sequential(RandomErasing(p=1.0)), id="nn-sequential"),
    ],
)
def test_random_erasing_runs_on_the_normalised_tensor(augmentation: torch.nn.Module | Compose) -> None:
    """Erasing fills a region with zero in normalised coordinates, even inside containers."""
    preprocessing = ReIDPreprocessing(input_size=(64, 32))
    crop = Image.new("RGB", (32, 64), (255, 255, 255))  # white normalises to about 2, never to 0

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        tensor = build_train_transform(preprocessing, [augmentation])(crop)

    assert (tensor == 0).any()


@pytest.mark.parametrize(
    "group",
    [
        pytest.param(v2.RandomApply([RandomHorizontalFlip(), RandomErasing()], p=0.0), id="random-apply"),
        pytest.param(torch.nn.Sequential(RandomHorizontalFlip(), RandomErasing(p=0.0)), id="nn-sequential"),
    ],
)
def test_rejects_a_mixed_group_before_sampling(group: torch.nn.Module) -> None:
    """Splitting a single random decision across image and tensor stages would change its meaning."""
    with pytest.raises(ValueError, match="RandomErasing.*top level"):
        build_train_transform(ReIDPreprocessing(), [group])


def test_checks_crop_size_after_pickling_when_random_apply_changes_size() -> None:
    """A worker must reject a wrong-sized crop even if the construction probe skipped the transform."""
    preprocessing = ReIDPreprocessing(input_size=(64, 32))
    crop = Image.new("RGB", (32, 64))
    random_crop = v2.RandomApply([CenterCrop((48, 24))], p=0.0)
    transform = build_train_transform(preprocessing, [random_crop])
    assert torch.equal(transform(crop), preprocessing.build_crop_transform()(crop))

    random_crop.p = 1.0
    worker_transform = pickle.loads(pickle.dumps(transform))
    with pytest.raises(ValueError, match="augmentations give 48x24 crops, but the model's input size is 64x32"):
        worker_transform(crop)
