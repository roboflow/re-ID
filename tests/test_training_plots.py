# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Tests of the plots of a training run, called directly without training a model."""

from __future__ import annotations

import io
import json
import math
from collections.abc import Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from reid import ReIDSplit, plot_training_history
from reid.training.plots import _project_with_pca, save_embeddings_plot, select_embeddings_plot_crops


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    """Close the figures a test opens, since matplotlib keeps them open and warns above 20."""
    yield
    plt.close("all")


def _write_run(output_dir: Path, rows: list[str]) -> Path:
    """Write the files ``plot_training_history`` reads, for a run that picked ``best/`` by ``map``."""
    output_dir.mkdir()
    (output_dir / "metrics.csv").write_text("\n".join(["epoch,lr,train/loss,val/map,val/rank1", *rows]) + "\n")
    (output_dir / "training_config.json").write_text(json.dumps({"checkpoint_metric": "map"}))
    return output_dir


def _history(scores: list[float | None]) -> list[dict[str, float]]:
    """A history of ``val/map`` scores, ``scores[0]`` before training, with ``None`` for an epoch without a score."""
    history = []
    for epoch, score in enumerate(scores):
        row = {"epoch": epoch} if epoch == 0 else {"epoch": epoch, "lr": 0.1, "train/loss": 2.0}
        history.append(row if score is None else {**row, "val/map": score})
    return history


def _marked_epochs(figure: Figure) -> dict[str, list[float]]:
    """The epochs marked by a dashed vertical line, by the title of the panel."""
    return {
        axes.get_title(): [line.get_xdata()[0] for line in axes.lines if line.get_linestyle() == "--"]
        for axes in figure.axes
    }


class TestTrainingHistory:
    """The panels of ``plot_training_history`` and the epoch it marks as the best."""

    @pytest.mark.filterwarnings("error::UserWarning")
    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize(
        ("rows", "marked"),
        [
            pytest.param(["0,,,50,60"], [], id="stopped-before-epoch-1-was-scored"),
            pytest.param(["0,,,50,60", "1,0.1,2.0,,"], [], id="first-validation-failed"),
            pytest.param(
                ["0,,,50,60", "1,0.1,2.0,70,75", "2,0.1,1.5,80,70", "3,0.1,1.2,60,65", "4,0.1,1.0,,"],
                [2],
                id="later-validation-failed",
            ),
        ],
    )
    def test_plots_a_run_that_stopped_early(self, tmp_path: Path, rows: list[str], marked: list[float]) -> None:
        figure = plot_training_history(_write_run(tmp_path / "out", rows))
        figure.savefig(io.BytesIO())  # matplotlib lays the panels out, and warns, only when it draws them

        assert _marked_epochs(figure) == {"losses": marked, "validation": marked, "learning rate": []}

    def test_plots_every_column_by_epoch(self, tmp_path: Path) -> None:
        output_dir = _write_run(tmp_path / "out", ["0,,,50,60", "1,0.1,2.0,70,75", "2,0.01,1.5,80,"])

        figure = plot_training_history(str(output_dir), checkpoint_metric=None)

        curves = {
            axes.get_title(): {
                line.get_label(): (list(line.get_xdata()), list(line.get_ydata())) for line in axes.lines
            }
            for axes in figure.axes
        }
        assert curves == {  # and no line that marks a best epoch
            "losses": {"train/loss": ([1, 2], [2.0, 1.5])},
            "validation": {"val/map": ([0, 1, 2], [50, 70, 80]), "val/rank1": ([0, 1], [60, 75])},
            "learning rate": {"lr": ([1, 2], [0.1, 0.01])},
        }

    @pytest.mark.parametrize(
        ("missing", "message"),
        [("metrics.csv", "holds no metrics.csv"), ("training_config.json", "training_config.json")],
    )
    def test_rejects_a_folder_without_a_file_of_the_run(self, tmp_path: Path, missing: str, message: str) -> None:
        output_dir = _write_run(tmp_path / "out", ["0,,,50,60", "1,0.1,2.0,70,75"])
        (output_dir / missing).unlink()

        with pytest.raises(FileNotFoundError, match=message):
            plot_training_history(output_dir)

    def test_named_metric_needs_no_training_config(self, tmp_path: Path) -> None:
        output_dir = _write_run(tmp_path / "out", ["0,,,50,60", "1,0.1,2.0,70,75"])
        (output_dir / "training_config.json").unlink()

        figure = plot_training_history(output_dir, checkpoint_metric="rank1")

        assert _marked_epochs(figure) == {"losses": [1], "validation": [1], "learning rate": []}

    @pytest.mark.parametrize(
        ("checkpoint_metric", "best_epoch", "label"), [("auto", 2, "best val/map"), ("rank1", 1, "best val/rank1")]
    )
    def test_label_names_the_metric_that_marks_a_history_list(
        self, checkpoint_metric: str, best_epoch: int, label: str
    ) -> None:
        """A list doesn't say which metric picked ``best/``, so the plot says which one it marks by."""
        history = [
            {"epoch": 0, "val/map": 50.0, "val/rank1": 60.0},
            {"epoch": 1, "lr": 0.1, "train/loss": 2.0, "val/map": 70.0, "val/rank1": 90.0},
            {"epoch": 2, "lr": 0.1, "train/loss": 1.5, "val/map": 80.0, "val/rank1": 75.0},
            {"epoch": 3, "lr": 0.1, "train/loss": 1.2, "val/map": 60.0, "val/rank1": 65.0},
        ]

        figure = plot_training_history(history, checkpoint_metric)

        _, validation, _ = figure.axes
        assert _marked_epochs(figure)["validation"] == [best_epoch]
        assert [text.get_text().strip() for text in validation.texts] == [label]

    def test_auto_marks_a_re_association_list_by_mrr(self) -> None:
        history = [
            {"epoch": 0, "val/rank1": 50.0, "val/mrr": 60.0},
            {"epoch": 1, "lr": 0.1, "train/loss": 2.0, "val/rank1": 90.0, "val/mrr": 70.0},
            {"epoch": 2, "lr": 0.1, "train/loss": 1.5, "val/rank1": 75.0, "val/mrr": 80.0},
            {"epoch": 3, "lr": 0.1, "train/loss": 1.2, "val/rank1": 65.0, "val/mrr": 60.0},
        ]

        figure = plot_training_history(history)

        assert _marked_epochs(figure) == {"losses": [2], "validation": [2], "learning rate": []}

    def test_auto_marks_nothing_in_a_list_without_validation(self) -> None:
        history = _history([None, None, None])[1:]  # without val_data, train returns no row for before training

        figure = plot_training_history(history)

        assert _marked_epochs(figure) == {"losses": [], "learning rate": []}

    @pytest.mark.parametrize("checkpoint_metric", ["auto", "map"])
    @pytest.mark.parametrize(
        ("scores", "marked"),
        [
            pytest.param([50.0, 70.0, 60.0, None], [1], id="blank-last-row"),
            pytest.param([50.0, math.nan, 70.0, 60.0], [2], id="nan-in-epoch-1"),
            pytest.param([50.0, math.nan, math.nan], [], id="nan-after-every-epoch"),
            pytest.param([50.0, 70.0, math.inf, 60.0], [2], id="infinity-is-a-score"),
        ],
    )
    def test_marks_the_epoch_train_would_pick(
        self, scores: list[float | None], marked: list[float], checkpoint_metric: str
    ) -> None:
        """``train`` keeps the last epoch whose score is at least the best so far, which a NaN never is."""
        figure = plot_training_history(_history(scores), checkpoint_metric)

        assert _marked_epochs(figure) == {"losses": marked, "validation": marked, "learning rate": []}

    @pytest.mark.parametrize("from_folder", [False, True])
    def test_rejects_a_history_without_epochs(self, tmp_path: Path, from_folder: bool) -> None:
        history = _write_run(tmp_path / "out", rows=[]) if from_folder else []

        with pytest.raises(ValueError, match="history holds no epochs"):
            plot_training_history(history)

    @pytest.mark.parametrize(
        ("scores", "checkpoint_metric", "message"),
        [
            pytest.param([50.0, 70.0], "mAP", "'mAP' isn't a metric of the history, which holds map", id="misspelled"),
            pytest.param([None, None], "map", "the history holds no validation scores", id="no-scores-at-all"),
        ],
    )
    def test_rejects_a_metric_the_history_does_not_hold(
        self, scores: list[float | None], checkpoint_metric: str, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            plot_training_history(_history(scores), checkpoint_metric)


def _val_data(pids: list[int]) -> ReIDSplit:
    """A split whose images don't exist, each with its index as its path and camera ID."""
    return ReIDSplit(
        image_paths=[str(index) for index in range(len(pids))], pids=np.array(pids), camids=np.arange(len(pids))
    )


class TestCropSelection:
    """The validation crops the embeddings plots show."""

    @pytest.mark.parametrize(
        ("pids", "num_people", "expected"),
        [
            pytest.param([7, 5, 2, 5, 7, 5], 2, [1, 3, 5, 0, 4], id="most-crops-first"),
            # 20 people, since a sort that doesn't keep ties in order can still get a few right
            pytest.param(list(range(19, -1, -1)), 3, [19, 18, 17], id="a-tie-goes-to-the-lower-ids"),
            pytest.param([-1, -1, -1, 3, 5, 5], 1, [4, 5], id="no-junk-person"),
        ],
    )
    def test_picks_the_people_with_the_most_crops(self, pids: list[int], num_people: int, expected: list[int]) -> None:
        selected = select_embeddings_plot_crops(_val_data(pids), num_people)

        assert selected.image_paths == tuple(str(index) for index in expected)
        assert selected.pids.tolist() == [pids[index] for index in expected]
        assert selected.camids.tolist() == expected

    def test_spreads_20_crops_over_a_person_with_41(self) -> None:
        selected = select_embeddings_plot_crops(_val_data([3] * 41), num_people=1)

        crops = selected.camids
        assert len(crops) == 20
        assert (crops[0], crops[-1]) == (0, 40)
        assert set(np.diff(crops)) <= {2, 3}  # 19 steps over 40 crops, so 2.1 crops each


class TestEmbeddingsPlot:
    """The figure ``save_embeddings_plot`` writes."""

    @pytest.mark.parametrize(("distance", "gaps"), [("cosine", [0, 0]), ("euclidean", [2, 1])])
    def test_only_cosine_ignores_the_length_of_embeddings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, distance: str, gaps: list[float]
    ) -> None:
        saved: list[Figure] = []
        monkeypatch.setattr(Figure, "savefig", lambda figure, path: saved.append(figure))
        # Each person's 2 crops point the same way, person 0's at lengths 1 and 3 and person 1's at lengths 1 and 2.
        # The projection of 2-number embeddings only turns them, so it keeps their distances
        embeddings = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 1.0], [0.0, 2.0]])

        save_embeddings_plot(embeddings, np.array([0, 0, 1, 1]), distance, "epoch 1", tmp_path / "epoch_01.png")

        (axes,) = saved[0].axes
        points_by_person = [np.asarray(scatter.get_offsets()) for scatter in axes.collections]
        assert [np.linalg.norm(first - second) for first, second in points_by_person] == pytest.approx(gaps, abs=1e-6)

    @pytest.mark.parametrize(("num_people", "has_legend"), [(20, True), (21, False)])
    def test_has_a_legend_up_to_20_people(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, num_people: int, has_legend: bool
    ) -> None:
        saved: list[Figure] = []
        monkeypatch.setattr(Figure, "savefig", lambda figure, path: saved.append(figure))
        embeddings = np.random.default_rng(0).normal(size=(num_people, 8))  # one crop of each person

        save_embeddings_plot(embeddings, np.arange(num_people), "cosine", "epoch 1", tmp_path / "epoch_01.png")

        (axes,) = saved[0].axes
        assert (axes.get_legend() is not None) == has_legend


class TestProjection:
    """The 2-D points of the embeddings plots."""

    def test_points_are_the_offsets_from_the_mean_along_the_widest_directions(self) -> None:
        # Around a mean of (5, 5, 5), the first number varies most, then the second, and the third not at all
        embeddings = np.array([[3, 0, 0], [-3, 0, 0], [0, 1, 0], [0, -1, 0]]) + 5.0

        points = _project_with_pca(embeddings)

        np.testing.assert_allclose(points, [[3, 0], [-3, 0], [0, 1], [0, -1]], atol=1e-12)

    @pytest.mark.parametrize(
        ("embeddings", "expected"),
        [
            pytest.param([[0, 1, 2, 3, 4, 5, 6, 7]], [[0, 0]], id="one-crop"),
            pytest.param(
                [[5], [1], [3], [0], [1]], [[3, 0], [-1, 0], [1, 0], [-2, 0], [-1, 0]], id="one-number-embeddings"
            ),
        ],
    )
    def test_second_coordinate_is_0_with_a_single_component(
        self, embeddings: list[list[float]], expected: list[list[float]]
    ) -> None:
        points = _project_with_pca(np.array(embeddings, dtype=float))

        np.testing.assert_allclose(points, expected, atol=1e-12)
