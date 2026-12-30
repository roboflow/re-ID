# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Training augmentation around the inference crop pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

from PIL import Image
from torch import Tensor, nn
from torchvision.transforms import Compose, RandomApply, RandomChoice, RandomErasing, RandomOrder, v2

from reid.preprocessing import ReIDPreprocessing

_CONTAINERS = (
    nn.Sequential,
    Compose,
    RandomApply,
    RandomChoice,
    RandomOrder,
    v2.Compose,
    v2.RandomApply,
    v2.RandomChoice,
    v2.RandomOrder,
)


def _runs_on_tensor(augmentation: object) -> bool:
    """Keep each container intact so its random decisions apply to the whole group."""
    if not isinstance(augmentation, _CONTAINERS):
        return isinstance(augmentation, (RandomErasing, v2.RandomErasing))

    # nn.Sequential iterates over its modules; the torchvision containers list theirs in transforms
    children = augmentation if isinstance(augmentation, nn.Sequential) else augmentation.transforms
    stages = {_runs_on_tensor(child) for child in children}
    if len(stages) > 1:
        raise ValueError(
            "RandomErasing cannot share a container with image augmentations. "
            "Pass it at the top level so it runs after normalisation."
        )
    return True in stages


def _check_crop_size(crop: Tensor, *, input_size: tuple[int, int]) -> Tensor:
    """Reject size changes even when a random augmentation skipped the initial probe."""
    height, width = input_size
    _, crop_height, crop_width = crop.shape
    if (crop_height, crop_width) != (height, width):
        raise ValueError(
            f"augmentations give {crop_height}x{crop_width} crops, but the model's input size is {height}x{width}, "
            "so it would train on crops of a size inference never sees. Leave out the transforms that crop or "
            "resize, or change input_size in the model's preprocessing."
        )
    return crop


def build_train_transform(preprocessing: ReIDPreprocessing, augmentations: Sequence[nn.Module | Compose]) -> Compose:
    """Build the training pipeline for an RGB PIL crop.

    The pipeline runs the model's resize, the augmentations in order, then the model's ``ToTensor`` and ``Normalize``.
    ``RandomErasing`` (``torchvision.transforms`` or ``transforms.v2``) and containers holding only erasers run after
    ``Normalize``. Keep image augmentations in separate containers.

    Args:
        preprocessing: The model's preprocessing, which sets the resize and the normalisation.
        augmentations: ``torchvision.transforms`` objects. ``()`` gives the inference pipeline.

    Returns:
        Transform from an RGB PIL image to a normalised tensor at ``preprocessing.input_size``.

    Raises:
        ValueError: If a container mixes erasing and image augmentations, or if any crop changes size.
    """
    on_image, on_tensor = [], []
    for augmentation in augmentations:
        if _runs_on_tensor(augmentation):
            on_tensor.append(augmentation)
        else:
            on_image.append(augmentation)
    resize, to_tensor, normalize = preprocessing.build_crop_transform().transforms
    check_size = partial(_check_crop_size, input_size=preprocessing.input_size)
    pipeline = Compose([resize, *on_image, to_tensor, normalize, *on_tensor, check_size])

    # Catch fixed size changes before training opens the dataset.
    height, width = preprocessing.input_size
    pipeline(Image.new("RGB", (width, height)))
    return pipeline
