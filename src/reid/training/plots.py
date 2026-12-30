# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Plots of a training run, its curves by epoch and the embeddings of a few validation people after each epoch."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from reid.data import ReIDSplit
from reid.eval.metrics import _l2_normalize
from reid.training.outputs import read_metrics_csv


def plot_training_history(
    history: list[dict[str, float]] | str | Path, checkpoint_metric: str | None = "auto"
) -> Figure:
    """Plot a training run's losses, learning rate and validation scores by epoch, and return the figure.

    The figure stacks a panel of the losses, a panel of the validation metrics for a run with validation, starting
    from the scores before training, and a panel of the learning rate on a log scale, on one epoch axis. A dashed line
    on the losses and validation panels marks the best epoch by ``checkpoint_metric``. In a notebook the figure shows
    under the cell.

    Args:
        history: The list ``ReIDModel.train`` returns, or the ``output_dir`` of a run, whose ``metrics.csv`` is read.
        checkpoint_metric: Metric whose best epoch is marked. For an ``output_dir``, ``"auto"`` takes the one the run's
            ``training_config.json`` names, so the mark is the epoch in ``best/``. For a list, ``"auto"`` takes
            ``"mrr"`` or ``"map"``, whichever the history holds, as ``train`` picks for re-association and retrieval.
            The mark of a list is the epoch in ``best/`` only if ``train`` used the same ``checkpoint_metric`` and had
            an ``output_dir``. ``None`` marks nothing.

    Returns:
        A matplotlib ``Figure``.

    Raises:
        FileNotFoundError: If ``history`` is a folder without ``metrics.csv``. Also if it has no
            ``training_config.json``, but only when ``checkpoint_metric`` is ``"auto"``.
        ValueError: If the history holds no epochs, or no scores of ``checkpoint_metric``.
    """
    # Read the history from the run's output_dir
    output_dir = None
    if isinstance(history, (str, Path)):
        output_dir = Path(history)
        if not (output_dir / "metrics.csv").exists():
            raise FileNotFoundError(
                f"{output_dir} holds no metrics.csv. Pass the output_dir of a ReIDModel.train run, or the list "
                "train returns."
            )
        history = read_metrics_csv(output_dir)
    if not history:
        raise ValueError(
            "The history holds no epochs. Pass the list ReIDModel.train returns, or the output_dir of a run that has "
            "trained its first epoch."
        )

    # The columns of every row, since a run whose validation failed ends on a row without scores
    columns = list(dict.fromkeys(name for row in history for name in row))
    checkpoint_metric = _metric_to_mark(checkpoint_metric, output_dir, columns)

    # The columns each panel plots, top to bottom
    curves_by_panel = {"losses": [name for name in columns if name.startswith("train/")]}
    if any(name.startswith("val/") for name in columns):
        curves_by_panel["validation"] = [name for name in columns if name.startswith("val/")]
    curves_by_panel["learning rate"] = ["lr"]

    # The best epoch, picked as train picks the one it saves to best/, by the highest score after training, a tie going
    # to the later epoch and a NaN never picked. A run that stopped before it scored a trained epoch has none
    best_epoch = None
    if checkpoint_metric is not None:
        metric = f"val/{checkpoint_metric}"
        scored = [row for row in history if row["epoch"] > 0 and metric in row and not math.isnan(row[metric])]
        if scored:
            best_epoch = max(scored, key=lambda row: (row[metric], row["epoch"]))["epoch"]

    # One panel per group, sharing the epoch axis
    figure, panels = plt.subplots(
        len(curves_by_panel), 1, sharex=True, figsize=(8, 2.5 * len(curves_by_panel)), layout="constrained"
    )
    for axes, (title, names) in zip(panels, curves_by_panel.items()):
        for name in names:
            rows = [row for row in history if name in row]
            axes.plot([row["epoch"] for row in rows], [row[name] for row in rows], marker="o", markersize=3, label=name)
        if best_epoch is not None and title != "learning rate":
            axes.axvline(best_epoch, color="0.4", linestyle="--", linewidth=1)
        if best_epoch is not None and title == "validation":
            # Near the bottom, by the line, since the curves peak at the top there
            label = f"best val/{checkpoint_metric} "
            axes.text(best_epoch, 0.03, label, transform=axes.get_xaxis_transform(), ha="right", color="0.4")
        axes.set_title(title)
        axes.grid(alpha=0.3)
        if len(names) > 1:
            axes.legend()
    panels[-1].set_yscale("log")  # the learning rate

    # Ticks only on whole epochs that ran, since matplotlib can place one at 2.5 or past the last epoch
    panels[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    panels[-1].set_xlim(history[0]["epoch"] - 0.5, history[-1]["epoch"] + 0.5)
    panels[-1].set_xlabel("epoch")
    panels[-1].xaxis.set_major_formatter(_epoch_tick_label)
    return figure


def _metric_to_mark(checkpoint_metric: str | None, output_dir: Path | None, columns: list[str]) -> str | None:
    """Return the metric whose best epoch ``plot_training_history`` marks, turning ``"auto"`` into its name.

    Args:
        checkpoint_metric: The argument of ``plot_training_history``.
        output_dir: The run's output folder, or ``None`` for a history passed as a list.
        columns: Every column of the history.

    Raises:
        ValueError: If the history holds no scores of the metric.
    """
    if checkpoint_metric == "auto":
        # The metric that picked best/, None for a run without validation
        if output_dir is not None:
            checkpoint_metric = json.loads((output_dir / "training_config.json").read_text())["checkpoint_metric"]
        # re-association reports val/mrr and retrieval reports val/map
        elif "val/mrr" in columns:
            checkpoint_metric = "mrr"
        elif "val/map" in columns:
            checkpoint_metric = "map"
        else:
            checkpoint_metric = None

    metrics = [name.removeprefix("val/") for name in columns if name.startswith("val/")]
    if checkpoint_metric is not None and not metrics:
        raise ValueError(
            f"checkpoint_metric={checkpoint_metric!r} has no best epoch, since the history holds no validation "
            "scores. Pass None to mark nothing."
        )
    if checkpoint_metric not in (None, *metrics):
        raise ValueError(
            f"checkpoint_metric={checkpoint_metric!r} isn't a metric of the history, which holds "
            f"{', '.join(metrics)}. Pass one of them, without the val/ prefix, or None to mark nothing."
        )
    return checkpoint_metric


def _epoch_tick_label(epoch: float, position: int) -> str:
    """Label the tick of ``epoch`` on the x axis, reading "before training" for epoch 0."""
    return "before training" if epoch == 0 else f"{epoch:g}"


def select_embeddings_plot_crops(val_data: ReIDSplit, num_people: int) -> ReIDSplit:
    """Pick the validation crops the embeddings plots show.

    They are the ``num_people`` people with the most crops, leaving out ``val_data.gallery_junk_pids``, and up to 20
    crops of each, spread evenly over that person's crops in order. A tie in the number of crops goes to the lower
    person ID.
    """
    # Count the crops of each person, leaving out the junk person IDs
    kept = ~np.isin(val_data.pids, list(val_data.gallery_junk_pids))
    people, crop_counts = np.unique(val_data.pids[kept], return_counts=True)

    # The num_people people with the most crops, and up to 20 crops of each
    most_crops_first = np.argsort(-crop_counts, kind="stable")
    chosen: list[int] = []
    for person in people[most_crops_first[:num_people]]:
        crops = np.flatnonzero(val_data.pids == person)
        chosen.extend(crops[np.linspace(0, len(crops) - 1, min(20, len(crops))).astype(int)])
    return ReIDSplit(
        image_paths=[val_data.image_paths[index] for index in chosen],
        pids=val_data.pids[chosen],
        camids=val_data.camids[chosen],
    )


def save_embeddings_plot(embeddings: np.ndarray, pids: np.ndarray, distance: str, title: str, path: Path) -> None:
    """Save a scatter plot of ``embeddings`` projected onto their 2 principal components, one color per person.

    With the cosine distance, the embeddings are scaled to unit length first. A legend names the people if there are 20
    or fewer.

    Args:
        embeddings: One embedding per crop, shape ``(N, D)``.
        pids: Person ID of each crop, shape ``(N,)``.
        distance: ``"cosine"`` or ``"euclidean"``, the distance validation compares the embeddings with.
        title: Title of the plot, such as ``"before training"`` or ``"epoch 3"``.
        path: PNG file to write. Its folder is created if missing.
    """
    if distance == "cosine":
        embeddings = _l2_normalize(embeddings)
    points = _project_with_pca(embeddings)

    # One color per person, from matplotlib's 10 or 20 distinct colors, or spread along turbo for more people
    people = np.unique(pids)
    if len(people) <= 10:
        colors = colormaps["tab10"].colors
    elif len(people) <= 20:
        colors = colormaps["tab20"].colors
    else:
        colors = colormaps["turbo"](np.linspace(0, 1, len(people)))

    figure = Figure(figsize=(6, 5), layout="constrained")
    axes = figure.subplots()
    for person, color in zip(people, colors):
        person_points = points[pids == person]
        axes.scatter(person_points[:, 0], person_points[:, 1], s=16, color=color, label=str(person))
    axes.set_title(title)
    axes.set_xlabel("principal component 1")
    axes.set_ylabel("principal component 2")
    if len(people) <= 20:  # above, the legend outgrows the figure and turbo's neighbouring colors look alike
        axes.legend(title="person ID", loc="center left", bbox_to_anchor=(1, 0.5))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)


def show_in_notebook(path: Path) -> None:
    """Show the image at ``path`` in the cell's output when running in a notebook, and do nothing elsewhere."""
    # A notebook runs its code in an IPython kernel, which a script never loads
    if "ipykernel" in sys.modules:
        from IPython.display import Image, display

        display(Image(filename=str(path)))


def _project_with_pca(embeddings: np.ndarray) -> np.ndarray:
    """Project ``embeddings`` onto their 2 principal components, and return the ``(N, 2)`` coordinates.

    A single crop, or embeddings of one number, have only 1 component, and their second coordinate is 0.
    """
    centred = embeddings - embeddings.mean(axis=0)
    _, _, components = np.linalg.svd(centred, full_matrices=False)
    components = components[:2]

    # Make the largest entry of each component positive, as scikit-learn's svd_flip does, so a component and its
    # negative, which fit equally well, always give the same picture
    largest_entries = components[np.arange(len(components)), np.abs(components).argmax(axis=1)]
    components = components * np.sign(largest_entries)[:, np.newaxis]
    points = centred @ components.T
    return np.pad(points, ((0, 0), (0, 2 - points.shape[1])))
