# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""``ReIDSplit``: image paths with their person and camera IDs."""

from __future__ import annotations

import numpy as np
import pytest

from reid.data import ReIDSplit


@pytest.mark.parametrize("field", ["pids", "camids"])
def test_ids_must_line_up_with_the_images(field: str) -> None:
    ids = {"pids": np.array([1]), "camids": np.array([0])}
    ids[field] = np.array([1, 2])  # two IDs for one image

    with pytest.raises(ValueError, match=rf"{field} must hold one ID per image: expected shape \(1,\), got \(2,\)"):
        ReIDSplit(image_paths=["q"], **ids)


def test_images_cannot_be_added_after_the_check() -> None:
    split = ReIDSplit(image_paths=["q"], pids=np.array([1]), camids=np.array([0]))

    with pytest.raises(AttributeError):
        split.image_paths.append("extra")  # type: ignore[attr-defined]

    assert len(split.image_paths) == len(split.pids) == 1


def test_train_val_split_moves_whole_people_to_val() -> None:
    split = ReIDSplit(
        image_paths=["a1", "a2", "b1", "b2", "c1", "c2"],
        pids=np.array([1, 1, 2, 2, 3, 3]),
        camids=np.array([0, 1, 0, 1, 0, 1]),
    )

    train, val = split.train_val_split(num_val_identities=1)

    person = int(val.pids[0])
    assert list(val.pids) == [person, person]  # both images of the drawn person
    assert list(val.camids) == [0, 1]  # each image keeps its camera
    assert sorted(set(train.pids.tolist())) == sorted({1, 2, 3} - {person})  # everyone else, no one in both
    assert len(train) == 4


@pytest.mark.parametrize("num_val_identities", [-1, 0, 2, 3])
def test_train_val_split_rejects_invalid_identity_counts(num_val_identities: int) -> None:
    """Validation needs at least one person and must leave someone for training."""
    split = ReIDSplit(image_paths=["a1", "a2", "b1"], pids=np.array([1, 1, 2]), camids=np.array([0, 1, 0]))

    with pytest.raises(ValueError, match="num_val_identities"):
        split.train_val_split(num_val_identities=num_val_identities)


def test_train_val_split_repeats_partition_with_same_seed() -> None:
    """Reusing a seed reproduces both partitions even after a different draw."""
    pids = np.arange(16)
    split = ReIDSplit(image_paths=[str(pid) for pid in pids], pids=pids, camids=np.zeros_like(pids))

    train, val = split.train_val_split(num_val_identities=8, seed=7)
    _, other_val = split.train_val_split(num_val_identities=8, seed=42)
    repeated_train, repeated_val = split.train_val_split(num_val_identities=8, seed=7)

    assert repeated_train.image_paths == train.image_paths
    assert repeated_val.image_paths == val.image_paths
    assert other_val.image_paths != val.image_paths


@pytest.mark.parametrize(
    "junk_id",
    [
        pytest.param(-1, id="default"),  # marks a bad detection, as in Market-1501
        pytest.param(99, id="custom"),
    ],
)
def test_train_val_split_skips_junk_images_with_a_warning(junk_id: int) -> None:
    """Junk images land in neither split, and both splits keep the junk IDs of the data they came from."""
    split = ReIDSplit(
        image_paths=["bad_detection", "a1", "a2", "b1", "b2"],
        pids=np.array([junk_id, 1, 1, 2, 2]),
        camids=np.array([0, 0, 1, 0, 1]),
        gallery_junk_pids=frozenset({junk_id}),
    )

    with pytest.warns(UserWarning, match=f"Skipping 1 of the 5 images, whose person IDs {junk_id} mark junk"):
        train, val = split.train_val_split(num_val_identities=1)

    assert "bad_detection" not in train.image_paths + val.image_paths
    assert len(train) + len(val) == 4
    assert train.gallery_junk_pids == val.gallery_junk_pids == {junk_id}
