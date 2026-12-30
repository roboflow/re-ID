# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Market-1501 and MSMT17 benchmark loaders."""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest

from reid.data import (
    ReIDSplit,
    load_market1501,
    load_market1501_test,
    load_market1501_train,
    load_msmt17,
    load_msmt17_test,
    load_msmt17_train,
    load_msmt17_val,
)


def _write_market1501(root: Path) -> None:
    """Write one Market-1501 query image and two test gallery images, one of them a distractor."""
    query_dir = root / "query"
    gallery_dir = root / "bounding_box_test"
    query_dir.mkdir()
    gallery_dir.mkdir()
    # The loaders read identities and cameras from file names only, so placeholder bytes are enough.
    (query_dir / "0001_c1s1_001051_00.jpg").write_bytes(b"jpeg")
    (gallery_dir / "0000_c1s1_000151_01.jpg").write_bytes(b"jpeg")
    (gallery_dir / "0002_c2s1_000851_01.jpg").write_bytes(b"jpeg")


def test_market1501_reads_person_ids_from_file_names(tmp_path: Path) -> None:
    _write_market1501(tmp_path)

    query, gallery = load_market1501_test(tmp_path)
    assert len(query) == 1
    assert query.pids.tolist() == [1]
    assert gallery.pids.tolist() == [0, 2]
    # Distractors (person 0) stay wrong candidates: torchreid's market1501.py drops only pid -1 images.
    assert gallery.gallery_junk_pids == frozenset({-1})


def test_market1501_train_reads_the_training_folder(tmp_path: Path) -> None:
    train_dir = tmp_path / "bounding_box_train"  # Market-1501's name for its training crops
    train_dir.mkdir()
    (train_dir / "0002_c1s1_000451_03.jpg").write_bytes(b"jpeg")
    (train_dir / "0007_c3s3_077419_03.jpg").write_bytes(b"jpeg")

    train = load_market1501_train(tmp_path)

    assert train.pids.tolist() == [2, 7]
    assert train.camids.tolist() == [0, 2]  # cameras c1 and c3 count from 1


_MSMT17_IMAGE = "0001/0001_019_07_0303morning_0020_1.jpg"  # the third field, 07, is the camera


def _write_msmt17(root: Path, list_line: str) -> None:
    """Write one MSMT17 test image, and query and gallery lists that both hold ``list_line``."""
    image_path = root / "test" / _MSMT17_IMAGE
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"jpeg")
    (root / "list_query.txt").write_text(list_line + "\n")
    (root / "list_gallery.txt").write_text(list_line + "\n")


def test_msmt17_reads_the_camera_from_the_file_name(tmp_path: Path) -> None:
    _write_msmt17(tmp_path, list_line=f"{_MSMT17_IMAGE} 42")

    query, gallery = load_msmt17_test(tmp_path)

    assert query.pids.tolist() == [42]  # the person ID comes from the list line
    assert query.camids.tolist() == [6]  # camera field 07 counts from 1
    assert gallery.camids.tolist() == [6]
    assert gallery.gallery_junk_pids == frozenset({-1})


def test_msmt17_rejects_list_lines_with_extra_columns(tmp_path: Path) -> None:
    _write_msmt17(tmp_path, list_line=f"{_MSMT17_IMAGE} 42 7")  # a camera column the official lists do not have

    with pytest.raises(ValueError, match="list_query.txt:1: expected 'path pid'"):
        load_msmt17_test(tmp_path)


@pytest.mark.parametrize(
    "bad_line, cause",
    [
        pytest.param("0000/noname.jpg 0", IndexError, id="malformed-name"),
        pytest.param(f"{_MSMT17_IMAGE} abc", ValueError, id="non-numeric-person-id"),
    ],
)
def test_msmt17_names_the_list_line_it_cannot_parse(tmp_path: Path, bad_line: str, cause: type[Exception]) -> None:
    _write_msmt17(tmp_path, list_line=f"{_MSMT17_IMAGE} 42\n{bad_line}")

    with pytest.raises(ValueError, match="list_query.txt:2: expected a numeric pid") as raised:
        load_msmt17_test(tmp_path)

    assert isinstance(raised.value.__cause__, cause)


_MSMT17_TRAIN_IMAGE = "0000/0000_000_01_0303morning_0015_0.jpg"
_MSMT17_VAL_IMAGE = "0000/0000_007_14_0303morning_0036_0.jpg"


@pytest.mark.parametrize(
    "loader, image", [(load_msmt17_train, _MSMT17_TRAIN_IMAGE), (load_msmt17_val, _MSMT17_VAL_IMAGE)]
)
def test_msmt17_train_and_val_each_read_their_own_list(
    tmp_path: Path, loader: Callable[[Path], ReIDSplit], image: str
) -> None:
    """Both lists name images under ``train/``, and the validation images stay out of the training split.

    torchreid's and fast-reid's ``msmt17.py`` read ``list_val.txt`` from ``train_dir`` and add it to the training
    images only under ``combineall``.
    """
    (tmp_path / "train").mkdir()  # the loader reads the lists and never opens an image
    (tmp_path / "list_train.txt").write_text(f"{_MSMT17_TRAIN_IMAGE} 0\n")
    (tmp_path / "list_val.txt").write_text(f"{_MSMT17_VAL_IMAGE} 0\n")

    loaded = loader(tmp_path)

    assert loaded.image_paths == (str(tmp_path / "train" / image),)


@pytest.mark.parametrize("as_file", [pytest.param(False, id="empty-folder"), pytest.param(True, id="regular-file")])
def test_market1501_train_rejects_a_training_path_without_images(tmp_path: Path, as_file: bool) -> None:
    train_path = tmp_path / "bounding_box_train"
    if as_file:
        train_path.write_bytes(b"")
    else:
        train_path.mkdir()

    with pytest.raises(FileNotFoundError, match="bounding_box_train"):
        load_market1501_train(tmp_path)


def test_msmt17_rejects_a_list_that_names_no_images(tmp_path: Path) -> None:
    (tmp_path / "train").mkdir()
    (tmp_path / "list_train.txt").write_text("\n  \n")

    with pytest.raises(ValueError, match="list_train.txt lists no images"):
        load_msmt17_train(tmp_path)


@pytest.mark.parametrize(
    "loader, root, folder, message, missing",
    [
        pytest.param(load_msmt17_test, "missing", None, "MSMT17 root not found", "missing", id="msmt17-root"),
        pytest.param(load_msmt17_train, ".", None, "MSMT17 sub-directory not found", "train", id="msmt17-folder"),
        pytest.param(load_msmt17_val, ".", "train", "MSMT17 list file not found", "list_val.txt", id="msmt17-list"),
        pytest.param(
            load_market1501_test, "missing", None, "Market-1501 root not found", "missing", id="market1501-root"
        ),
        pytest.param(
            load_market1501_train,
            ".",
            None,
            "Market-1501 sub-directory not found",
            "bounding_box_train",
            id="market1501-folder",
        ),
    ],
)
def test_loaders_name_the_missing_path(
    tmp_path: Path,
    loader: Callable[[Path], object],
    root: str,
    folder: str | None,
    message: str,
    missing: str,
) -> None:
    if folder is not None:
        (tmp_path / folder).mkdir()

    with pytest.raises(FileNotFoundError, match=rf"{message}: {re.escape(str(tmp_path / missing))}$"):
        loader(tmp_path / root)


@pytest.mark.parametrize(
    "old_loader, new_loader, write_dataset",
    [
        pytest.param(load_market1501, load_market1501_test, _write_market1501, id="market1501"),
        pytest.param(
            load_msmt17, load_msmt17_test, partial(_write_msmt17, list_line=f"{_MSMT17_IMAGE} 42"), id="msmt17"
        ),
    ],
)
def test_deprecated_loader_warns_and_returns_the_new_loaders_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    old_loader: Callable[[Path], tuple[ReIDSplit, ReIDSplit]],
    new_loader: Callable[[Path], tuple[ReIDSplit, ReIDSplit]],
    write_dataset: Callable[[Path], None],
) -> None:
    write_dataset(tmp_path)
    # pydeprecate warns once per process for each name, so reset its counter in case the name was already called.
    monkeypatch.setattr(old_loader._state, "warned_calls", 0)

    message = rf"v0\.2\.0 .*{re.escape(new_loader.__name__)}.* v0\.5\.0"  # deprecated in, replacement, removed in
    with pytest.warns(DeprecationWarning, match=message):
        old_splits = old_loader(tmp_path)

    for old_split, new_split in zip(old_splits, new_loader(tmp_path), strict=True):
        assert old_split.image_paths == new_split.image_paths
        assert old_split.pids.tolist() == new_split.pids.tolist()
        assert old_split.camids.tolist() == new_split.camids.tolist()
