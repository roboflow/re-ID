# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Tests of the plots of a training run, called directly without training a model."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from reid import plot_training_history
from reid.training.plots import _project_with_pca, save_embeddings_plot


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


class TestEmbeddingsPlot:
    """The figure ``save_embeddings_plot`` writes."""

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
