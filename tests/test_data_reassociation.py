# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Re-association candidate sets built from MOT crop names."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from reid.data import ReIDSplit, load_identity_folders
from reid.eval import ReassociationProtocol
from reid.eval.metrics import _compute_reid_metrics

from .crop_images import write_mot_crop


def _write_crops(root: Path, sequence: str, *, track_ids: tuple[int, ...], frames: tuple[int, ...]) -> None:
    """Write one crop per track at each frame."""
    for track_id in track_ids:
        for frame in frames:
            write_mot_crop(root, sequence, track_id, frame)


def _track_and_frame(path: str) -> tuple[int, int]:
    """Read the (track, frame) of a crop written by ``write_mot_crop``, such as ``S_2/S_000030.jpg``."""
    path = Path(path)
    return int(path.parent.name.rsplit("_", 1)[1]), int(path.stem.rsplit("_", 1)[1])


def test_candidates_are_deterministic_and_stay_in_their_sequence(tmp_path: Path) -> None:
    for sequence in ("seq_B", "seq_A"):  # underscores inside sequence names must survive parsing
        _write_crops(tmp_path, sequence, track_ids=(2, 1), frames=(0, 30))
    query, gallery, mask, _ = ReassociationProtocol().build_query_gallery(load_identity_folders(tmp_path))
    again_query, again_gallery, again_mask, _ = ReassociationProtocol().build_query_gallery(
        load_identity_folders(tmp_path)
    )
    assert query.image_paths == again_query.image_paths
    assert gallery.image_paths == again_gallery.image_paths
    assert mask.tolist() == again_mask.tolist()
    assert len(query) == 4
    assert len(gallery) == 4
    assert query.pids.tolist() == [0, 1, 2, 3]
    # Each frame-0 query ranks only the two tracks of its own sequence at frame 30.
    assert mask.sum(axis=1).tolist() == [2, 2, 2, 2]
    for query_path, eligible in zip(query.image_paths, mask):
        sequence = Path(query_path).parent.name.rsplit("_", 1)[0]
        assert all(
            Path(path).parent.name.rsplit("_", 1)[0] == sequence
            for path, included in zip(gallery.image_paths, eligible)
            if included
        )


def test_skipped_queries_are_counted_by_reason(tmp_path: Path) -> None:
    _write_crops(tmp_path, "S", track_ids=(1, 2, 3), frames=(0,))
    _write_crops(tmp_path, "S", track_ids=(1, 2), frames=(30,))
    _write_crops(tmp_path, "S", track_ids=(3,), frames=(60,))
    query, _, _, metadata = ReassociationProtocol(query_stride=30).build_query_gallery(load_identity_folders(tmp_path))
    # With a 30-frame gap: at frame 0, tracks 1 and 2 reappear at frame 30 and are scored, while track 3 does not
    # reappear (absent positive). At frame 30, tracks 1 and 2 face a single person at frame 60 (insufficient
    # candidates). At frame 60, track 3 has no frame 90 at all (missing future).
    assert len(query) == 2
    assert metadata["skipped_missing_future"] == 1
    assert metadata["skipped_absent_positive"] == 1
    assert metadata["skipped_insufficient_candidates"] == 2
    assert metadata["num_skipped_queries"] == 4


def test_each_query_is_compared_with_the_people_exactly_gap_frames_later(tmp_path: Path) -> None:
    """Queries at frames 0 and 60 see only the crops 30 frames later, at 30 and 90.

    Crops at frames 29 and 31 sit one frame either side of that gap and must never be candidates.
    """
    _write_crops(tmp_path, "S", track_ids=(1, 2), frames=(0, 29, 30, 31, 60, 90))

    query, gallery, mask, _ = ReassociationProtocol(gap_frames=30, query_stride=60).build_query_gallery(
        load_identity_folders(tmp_path)
    )

    # (track, frame) of each query, mapped to the (track, frame) of the crops it is compared with.
    candidates = {
        _track_and_frame(query_path): sorted(
            _track_and_frame(path) for path, keep in zip(gallery.image_paths, row) if keep
        )
        for query_path, row in zip(query.image_paths, mask)
    }
    assert candidates == {
        (1, 0): [(1, 30), (2, 30)],
        (2, 0): [(1, 30), (2, 30)],
        (1, 60): [(1, 90), (2, 90)],
        (2, 60): [(1, 90), (2, 90)],
    }


def test_explicit_splits_match_people_by_sequence_and_track(tmp_path: Path) -> None:
    """``load_identity_folders`` numbers each folder's people from 0, so the two folders disagree on track 2's ID."""
    _write_crops(tmp_path / "query", "S", track_ids=(2, 3), frames=(0,))  # loaded as person IDs 0 and 1
    # Frame-30 crops of the query folder are never candidates, not even track 4, which the gallery lacks.
    _write_crops(tmp_path / "query", "S", track_ids=(2, 3, 4), frames=(30,))
    _write_crops(tmp_path / "gallery", "S", track_ids=(1, 2, 3), frames=(30,))  # loaded as person IDs 0, 1 and 2

    query, gallery, mask, metadata = ReassociationProtocol(gap_frames=30).build_query_gallery(
        load_identity_folders(tmp_path / "query"), load_identity_folders(tmp_path / "gallery")
    )

    assert gallery.image_paths == tuple(
        str(tmp_path / "gallery" / f"S_{track_id}" / "S_000030.jpg") for track_id in (1, 2, 3)
    )
    assert mask.tolist() == [[True, True, True], [True, True, True]]
    assert metadata["source"] == "explicit"
    # Track of each query, mapped to the tracks of the gallery crops that share its person ID.
    correct_matches = {
        _track_and_frame(query_path)[0]: [
            _track_and_frame(path)[0] for path, pid in zip(gallery.image_paths, gallery.pids) if pid == query_pid
        ]
        for query_path, query_pid in zip(query.image_paths, query.pids)
    }
    assert correct_matches == {2: [2], 3: [3]}

    *_, derived = ReassociationProtocol(gap_frames=30).build_query_gallery(load_identity_folders(tmp_path / "query"))
    assert derived["source"] == "derived"


def test_the_gallery_must_be_a_split(tmp_path: Path) -> None:
    _write_crops(tmp_path, "S", track_ids=(1, 2), frames=(0,))
    with pytest.raises(TypeError, match="as the gallery, got str"):
        ReassociationProtocol().build_query_gallery(load_identity_folders(tmp_path), str(tmp_path))


def test_mrr_gives_partial_credit_to_matches_below_rank_1(tmp_path: Path) -> None:
    """Two queries: one finds its match first, the other second, so rank-1 is 50% and MRR is (1 + 1/2) / 2 = 75%."""
    _write_crops(tmp_path, "S", track_ids=(1, 2), frames=(0, 30))
    query, gallery, mask, _ = ReassociationProtocol().build_query_gallery(load_identity_folders(tmp_path))

    assert [_track_and_frame(path) for path in query.image_paths] == [(1, 0), (2, 0)]
    assert [_track_and_frame(path) for path in gallery.image_paths] == [(1, 30), (2, 30)]
    # Rows are the two queries, columns the two candidates, both in track order.
    distances = np.array(
        [
            [0.1, 0.5],  # track 1's query: its own crop is nearest, so the match is at rank 1
            [0.2, 0.4],  # track 2's query: track 1's crop is nearer, so the match is at rank 2
        ],
        dtype=np.float32,
    )
    metrics = _compute_reid_metrics(
        distances,
        q_pids=query.pids,
        g_pids=gallery.pids,
        q_camids=query.camids,
        g_camids=gallery.camids,
        candidate_mask=mask,
        exclude_same_pid_camid=ReassociationProtocol.exclude_same_pid_camid,
    )

    assert metrics.rank1 == pytest.approx(50.0)  # one of the two queries is right at rank 1
    assert ReassociationProtocol().metric_values(metrics)["mrr"] == pytest.approx(75.0)


def test_no_scorable_query_raises(tmp_path: Path) -> None:
    _write_crops(tmp_path, "S", track_ids=(1, 2), frames=(0,))
    with pytest.raises(ValueError, match="No re-association queries"):
        ReassociationProtocol().build_query_gallery(load_identity_folders(tmp_path))


@pytest.mark.parametrize("explicit", [pytest.param(False, id="derived"), pytest.param(True, id="explicit_gallery")])
def test_crops_dropped_by_the_stride_are_counted(tmp_path: Path, explicit: bool) -> None:
    """Only frame 0 is a multiple of the stride: the two crops at each of frames 10 and 30 are never queries."""
    query_root = tmp_path / "query"
    _write_crops(query_root, "S", track_ids=(1, 2), frames=(0, 10, 30))
    gallery = None
    if explicit:
        _write_crops(tmp_path / "gallery", "S", track_ids=(1, 2), frames=(30,))
        gallery = load_identity_folders(tmp_path / "gallery")

    query, _, _, metadata = ReassociationProtocol(gap_frames=30, query_stride=60).build_query_gallery(
        load_identity_folders(query_root), gallery
    )

    assert len(query) == 2
    assert metadata["num_off_stride_crops"] == 4
    assert metadata["num_skipped_queries"] == 0


def test_the_error_counts_the_crops_dropped_by_the_stride(tmp_path: Path) -> None:
    """Both crops have a match 30 frames later, but frame 100 is not a multiple of the stride."""
    _write_crops(tmp_path / "query", "S", track_ids=(1, 2), frames=(100,))
    _write_crops(tmp_path / "gallery", "S", track_ids=(1, 2), frames=(130,))
    query, gallery = load_identity_folders(tmp_path / "query"), load_identity_folders(tmp_path / "gallery")

    match = r"No re-association queries have a positive and at least two candidates\. .*query_stride=60: 2\."
    with pytest.raises(ValueError, match=match):
        ReassociationProtocol(gap_frames=30, query_stride=60).build_query_gallery(query, gallery)


def _with_junk(split: ReIDSplit, junk: tuple[tuple[int, int], ...]) -> ReIDSplit:
    """Relabel the crops at the given (track, frame) pairs with person ID 99, the split's only junk ID."""
    pids = [99 if _track_and_frame(path) in junk else pid for path, pid in zip(split.image_paths, split.pids.tolist())]
    return ReIDSplit(
        image_paths=split.image_paths, pids=np.array(pids), camids=split.camids, gallery_junk_pids=frozenset({99})
    )


def test_junk_gallery_crops_are_not_candidates(tmp_path: Path) -> None:
    """Track 3's gallery crop is junk: it is not ranked, and track 3's query has no correct match left."""
    _write_crops(tmp_path / "query", "S", track_ids=(1, 2, 3), frames=(0,))
    _write_crops(tmp_path / "gallery", "S", track_ids=(1, 2, 3), frames=(30,))
    gallery = _with_junk(load_identity_folders(tmp_path / "gallery"), ((3, 30),))

    query, candidates, mask, metadata = ReassociationProtocol(gap_frames=30).build_query_gallery(
        load_identity_folders(tmp_path / "query"), gallery
    )

    assert [_track_and_frame(path) for path in candidates.image_paths] == [(1, 30), (2, 30)]
    assert mask.tolist() == [[True, True], [True, True]]
    assert [_track_and_frame(path) for path in query.image_paths] == [(1, 0), (2, 0)]
    assert metadata["skipped_absent_positive"] == 1


def test_junk_crops_do_not_count_toward_the_two_candidates(tmp_path: Path) -> None:
    """With track 2's gallery crop junk, track 1's query faces a single candidate and cannot be scored."""
    _write_crops(tmp_path / "query", "S", track_ids=(1,), frames=(0,))
    _write_crops(tmp_path / "gallery", "S", track_ids=(1, 2), frames=(30,))
    query = load_identity_folders(tmp_path / "query")
    gallery = load_identity_folders(tmp_path / "gallery")
    protocol = ReassociationProtocol(gap_frames=30)

    assert len(protocol.build_query_gallery(query, gallery)[0]) == 1
    with pytest.raises(ValueError, match="No re-association queries"):
        protocol.build_query_gallery(query, _with_junk(gallery, ((2, 30),)))


def test_junk_crops_of_derived_data_are_still_queries(tmp_path: Path) -> None:
    """The junk set applies to the gallery side only: a junk crop is never a candidate but is still a query."""
    _write_crops(tmp_path, "S", track_ids=(1, 2, 3), frames=(0, 30))
    data = _with_junk(load_identity_folders(tmp_path), ((1, 0), (3, 30)))

    query, gallery, _, metadata = ReassociationProtocol(gap_frames=30).build_query_gallery(data)

    assert [_track_and_frame(path) for path in query.image_paths] == [(1, 0), (2, 0)]
    assert [_track_and_frame(path) for path in gallery.image_paths] == [(1, 30), (2, 30)]
    assert metadata["skipped_absent_positive"] == 1


def test_data_with_only_junk_crops_has_no_queries(tmp_path: Path) -> None:
    """Every crop is junk, so no query has a candidate, although both tracks reappear 30 frames later."""
    _write_crops(tmp_path, "S", track_ids=(1, 2), frames=(0, 30))
    data = _with_junk(load_identity_folders(tmp_path), ((1, 0), (1, 30), (2, 0), (2, 30)))

    with pytest.raises(ValueError, match="No re-association queries"):
        ReassociationProtocol(gap_frames=30).build_query_gallery(data)


def test_duplicate_frame_record_rejected(tmp_path: Path) -> None:
    _write_crops(tmp_path, "S", track_ids=(1, 2), frames=(0, 30))
    (tmp_path / "S_1" / "S_000000.png").touch()  # a second crop of track 1 at frame 0
    with pytest.raises(ValueError, match="Duplicate"):
        ReassociationProtocol().build_query_gallery(load_identity_folders(tmp_path))


@pytest.mark.parametrize(
    "directory, filename, match",
    [
        ("broken", "broken_0.jpg", "Malformed MOT crop identity folder"),
        ("S_1", "T_0.jpg", "sequence mismatch"),
        ("S_1", "S_bad.jpg", "sequence mismatch"),
    ],
    ids=["folder_without_track_id", "other_sequence", "frame_not_a_number"],
)
def test_malformed_names_rejected(tmp_path: Path, directory: str, filename: str, match: str) -> None:
    (tmp_path / directory).mkdir()
    (tmp_path / directory / filename).touch()
    with pytest.raises(ValueError, match=match):
        ReassociationProtocol().build_query_gallery(load_identity_folders(tmp_path))
