# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Tests of the ``ReIDModel.train`` recipe, freezing, validation, the state a run leaves, output folder and guards."""

from __future__ import annotations

import copy
import csv
import json
import math
import random
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.figure import Figure
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from torch.optim.lr_scheduler import OneCycleLR, StepLR
from torchvision.transforms import CenterCrop

from reid import (
    ReassociationProtocol,
    ReIDModel,
    ReIDPreprocessing,
    ReIDSplit,
    load_identity_folders,
    plot_training_history,
)
from reid.architectures import build_architecture
from reid.architectures.fastreid_sbs import FASTREID_SBS_ARCHITECTURE
from reid.eval import EvaluationProtocol, RetrievalProtocol
from reid.eval.metrics import ReIDMetrics

from .crop_images import write_identity_crops, write_mot_crop


def _osnet() -> ReIDModel:
    """OSNet x0.25 on 64x32 crops, small enough to train in a test on CPU."""
    return ReIDModel("osnet_x0_25", preprocessing=ReIDPreprocessing(input_size=(64, 32)), device="cpu")


def _small_backbone() -> nn.Sequential:
    """One convolution with an 8-number embedding and no ``trainable_when_frozen``."""
    return nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.AdaptiveAvgPool2d(1), nn.Flatten())


def _small_module() -> ReIDModel:
    """A model built from ``_small_backbone``, so it has no architecture name."""
    return ReIDModel(_small_backbone(), preprocessing=ReIDPreprocessing(input_size=(64, 32)), device="cpu")


@pytest.fixture
def crops(tmp_path: Path) -> ReIDSplit:
    write_identity_crops(tmp_path / "crops", num_ids=4, num_per=4)
    return load_identity_folders(tmp_path / "crops")


def _sequence_crops(root: Path, tracks_per_sequence: dict[str, int]) -> ReIDSplit:
    """2 crops of each track of each sequence, named like ``generate_mot_patches`` output."""
    for sequence, num_tracks in tracks_per_sequence.items():
        for track_id in range(1, num_tracks + 1):
            for frame in (0, 1):
                write_mot_crop(root, sequence, track_id, frame)
    return load_identity_folders(root)


def _write_text_as_image(path: Path) -> None:
    path.write_text("not an image", encoding="utf-8")


def _write_broken_png(path: Path) -> None:
    """Write a PNG whose header is fine and whose second block of pixels has an invalid name."""
    noise = np.random.default_rng(0).integers(0, 256, size=(256, 256, 3), dtype=np.uint8)  # too much for one block
    Image.fromarray(noise).save(path)
    header, first_block, rest = path.read_bytes().split(b"IDAT", 2)
    path.write_bytes(header + b"IDAT" + first_block + b"\x01\x02\x03\x04" + rest)


def _write_oversized_png(path: Path) -> None:
    """Write a small file with more pixels than Pillow agrees to open."""
    Image.new("1", (14_000, 14_000)).save(path)


def _write_png_with_long_text(path: Path) -> None:
    """Write an intact PNG with more compressed text than Pillow agrees to unpack."""
    text = PngInfo()
    text.add_text("comment", "x" * 2 * 1024 * 1024, zip=True)
    Image.new("RGB", (32, 64)).save(path, pnginfo=text)


def _with_unscored_crop(crops: ReIDSplit, path: Path) -> ReIDSplit:
    """Add ``path`` as the only crop of person 4, since retrieval scores people with at least 2."""
    return ReIDSplit(
        image_paths=[*crops.image_paths, str(path)], pids=np.append(crops.pids, 4), camids=np.append(crops.camids, -1)
    )


def _missing_crops(pids: list[int]) -> ReIDSplit:
    """A split whose images don't exist, so a check that runs after loading fails differently."""
    return ReIDSplit(
        image_paths=[f"missing/{index}.jpg" for index in range(len(pids))],
        pids=np.array(pids),
        camids=np.zeros(len(pids), dtype=int),
    )


def _missing_mot_crops(pids_by_sequence: dict[str, list[int]]) -> ReIDSplit:
    """A split whose images don't exist, one per person ID and sequence, named as ``generate_mot_patches`` does."""
    people = [(sequence, pid) for sequence, pids in pids_by_sequence.items() for pid in pids]
    return ReIDSplit(
        image_paths=[f"missing/{sequence}_{pid}/{sequence}_000000.jpg" for sequence, pid in people],
        pids=np.array([pid for _, pid in people]),
        camids=np.zeros(len(people), dtype=int),
    )


def _train(model: ReIDModel, data: ReIDSplit, **settings: object) -> list[dict[str, float]]:
    """Train one batch of 2 identities x 2 crops with no warmup or freezing, unless ``settings`` say otherwise."""
    defaults = {
        "epochs": 1,
        "steps_per_epoch": 1,
        "warmup_epochs": 0,
        "freeze_backbone_epochs": 0,
        "identities_per_batch": 2,
        "crops_per_identity": 2,
        "verbose": False,
    }
    return model.train(data, **{**defaults, **settings})


Run = tuple[ReIDModel, list[dict[str, float]], Path]


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """One 2-epoch run on 4 identities with the default batches per epoch, written to an output folder."""
    root = tmp_path_factory.mktemp("run")
    write_identity_crops(root / "crops", num_ids=4, num_per=4)
    model = _osnet()
    history = _train(
        model, load_identity_folders(root / "crops"), epochs=2, steps_per_epoch=None, output_dir=root / "out"
    )
    return model, history, root / "out"


class _LogitsShapeLoss(nn.Module):
    """Cross-entropy that records the shape of the logits it gets at each call, to tell which identities they cover."""

    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[tuple[int, ...]] = []

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        self.shapes.append(tuple(logits.shape))
        return F.cross_entropy(logits, labels)


class _ConstantLoss(nn.Module):
    """A loss that is always ``value``, to tell which loss ``train`` used."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return outputs.sum() * 0 + self.value  # tied to the outputs, so train can call backward() on it


def _set_validation_scores(
    monkeypatch: pytest.MonkeyPatch,
    scores: list[float | Exception],
    metric: str = "map",
    rank1: list[float] | None = None,
) -> list[dict[str, torch.Tensor]]:
    """Make ``train``'s validations return ``scores`` in order, so a test decides which epoch scores best.

    ``scores[0]`` is the score before training and ``scores[e]`` the score after epoch ``e``. An exception in place of
    a score is raised. ``rank1`` is reported after ``metric``, in the same order of epochs. Returns the list of the
    model's weights at each validation, filled in as ``train`` runs and indexed the same way.
    """
    weights_after_epoch: list[dict[str, torch.Tensor]] = []

    def validate(
        model: ReIDModel,
        val_data: ReIDSplit,
        val_gallery: ReIDSplit | None,
        val_protocol: object,
        plot_crops: ReIDSplit | None,
    ) -> tuple[dict[str, float], np.ndarray | None]:
        epoch = len(weights_after_epoch)  # 0 before training, then 1, 2, ...
        weights_after_epoch.append({name: value.clone() for name, value in model._backbone.state_dict().items()})
        if isinstance(scores[epoch], Exception):
            raise scores[epoch]
        # any embeddings for the embeddings plot, which these tests don't look at
        plot_embeddings = None if plot_crops is None else np.random.default_rng(0).normal(size=(len(plot_crops), 8))
        metrics = {f"val/{metric}": scores[epoch], **({} if rank1 is None else {"val/rank1": rank1[epoch]})}
        return metrics, plot_embeddings

    monkeypatch.setattr(ReIDModel, "_validate", validate)
    return weights_after_epoch


class _RandomLoss(nn.Module):
    """A loss scaled by a draw from ``random`` and one from numpy, so a change in either state changes training."""

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return outputs.pow(2).sum() * random.random() * np.random.rand()


class _HitsProtocol(EvaluationProtocol):
    """A protocol of its own that reports one metric, ``hits``, and draws from ``random`` and numpy."""

    metric_names = ("hits",)

    def _build_query_gallery(
        self, data: ReIDSplit, gallery: ReIDSplit | None = None
    ) -> tuple[ReIDSplit, ReIDSplit, np.ndarray | None, dict]:
        random.random()
        np.random.rand()
        return RetrievalProtocol()._build_query_gallery(data, gallery)

    def metric_values(self, metrics: ReIDMetrics) -> dict[str, float]:
        return {"hits": metrics.rank1}


class _Rank1Retrieval(RetrievalProtocol):
    """Retrieval without ``map``, the metric ``"auto"`` means for retrieval."""

    metric_names = ("rank1",)

    def metric_values(self, metrics: ReIDMetrics) -> dict[str, float]:
        return {"rank1": metrics.rank1}


class _RecordingLoss(_ConstantLoss):
    """A loss that is always 0 and records which identities each batch holds."""

    def __init__(self) -> None:
        super().__init__(0.0)
        self.batches: list[set[int]] = []

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        self.batches.append(set(labels.tolist()))
        return super().forward(outputs, labels)


class TestTraining:
    """The training recipe, and what a run does to the model."""

    def test_a_failed_run_restores_eval_mode_and_requires_grad(self) -> None:
        model = _osnet()

        with pytest.raises(FileNotFoundError, match="missing/"):
            _train(model, _missing_crops([0, 0, 1, 1]), epochs=2, freeze_backbone_epochs=1)  # fails in frozen epoch 1

        assert not model._backbone.training
        assert all(parameter.requires_grad for parameter in model._backbone.parameters())

    def test_learns_colour_coded_identities(self, tmp_path: Path) -> None:
        """The last epoch's loss falls below 0.8 of the first when training works."""
        rng = np.random.default_rng(0)
        for identity, colour in enumerate([(255, 40, 40), (40, 255, 40), (40, 40, 255), (255, 255, 40)]):
            (tmp_path / f"id_{identity}").mkdir()
            for index in range(8):
                crop = np.full((48, 24, 3), colour) + rng.normal(0, 20, (48, 24, 3))
                Image.fromarray(np.clip(crop, 0, 255).astype("uint8")).save(
                    tmp_path / f"id_{identity}" / f"{index}.jpg"
                )

        history = _train(
            _osnet(),
            load_identity_folders(tmp_path),
            epochs=2,
            steps_per_epoch=8,
            lr=1e-3,
            identities_per_batch=4,
            crops_per_identity=4,
        )

        assert history[-1]["train/loss"] < 0.8 * history[0]["train/loss"]

    @pytest.mark.parametrize(
        "epochs, warmup_epochs, expected_lr",
        [
            pytest.param(8, 2, [1 / 2, 1, 1, 1, 1, 1, 0.1, 0.01], id="warmup-then-drops-after-epochs-6-and-7"),
            pytest.param(1, 0, [1], id="one-epoch-run-trains-at-lr"),
            pytest.param(3, 0, [1, 1, 0.1], id="the-second-drop-comes-an-epoch-after-the-first"),
            pytest.param(
                8,
                7,
                [1 / 7, 2 / 7, 3 / 7, 4 / 7, 5 / 7, 6 / 7, 1, 0.1],
                id="a-drop-inside-the-warmup-moves-to-its-end",
            ),
        ],
    )
    def test_lr_warms_up_then_drops_after_three_quarters_and_seven_eighths(
        self, crops: ReIDSplit, epochs: int, warmup_epochs: int, expected_lr: list[float]
    ) -> None:
        history = _train(_small_module(), crops, epochs=epochs, warmup_epochs=warmup_epochs, lr=1.0)

        assert [row["lr"] for row in history] == pytest.approx(expected_lr)

    @pytest.mark.parametrize(
        "warmup_epochs, expected_lr",
        [
            pytest.param(2, [0.5, 1, 1, 0.5, 0.25], id="after-a-2-epoch-warmup"),
            pytest.param(0, [1, 0.5, 0.25, 0.125, 0.0625], id="from-the-first-epoch-without-warmup"),
        ],
    )
    def test_lr_scheduler_takes_over_after_the_warmup(
        self, crops: ReIDSplit, warmup_epochs: int, expected_lr: list[float]
    ) -> None:
        history = _train(
            _small_module(),
            crops,
            epochs=5,
            warmup_epochs=warmup_epochs,
            lr=1.0,
            lr_scheduler=StepLR,
            lr_scheduler_kwargs={"step_size": 1, "gamma": 0.5},
        )

        # StepLR starts at lr in the first epoch after the warmup, then halves it after every epoch
        assert [row["lr"] for row in history] == pytest.approx(expected_lr)

    def test_lr_is_the_seventh_positional_argument(self, crops: ReIDSplit) -> None:
        # output_dir, epochs, steps_per_epoch, identities_per_batch and crops_per_identity come before lr
        history = _small_module().train(
            crops, None, 1, 1, 2, 2, 0.5, warmup_epochs=0, freeze_backbone_epochs=0, verbose=False
        )

        assert history[0]["lr"] == 0.5

    def test_warns_when_the_warmup_is_longer_than_the_run(self, crops: ReIDSplit) -> None:
        with pytest.warns(UserWarning, match="the learning rate never reaches lr"):
            _train(_small_module(), crops, epochs=2, warmup_epochs=3)

    def test_trains_with_the_optimizer_passed(self, crops: ReIDSplit) -> None:
        built_with = []

        class RecordingSGD(torch.optim.SGD):
            def __init__(self, params: object, **kwargs: object) -> None:
                super().__init__(params, **kwargs)
                built_with.append(kwargs)

        _train(
            _small_module(), crops, lr=0.1, weight_decay=0.0, optimizer=RecordingSGD, optimizer_kwargs={"momentum": 0.9}
        )

        assert built_with == [{"lr": 0.1, "weight_decay": 0.0, "momentum": 0.9}]

    def test_same_seed_repeats_the_run(self, crops: ReIDSplit) -> None:
        first = _small_module()
        second = copy.deepcopy(first)

        _train(first, crops, seed=7)
        _train(second, crops, seed=7)

        for name, value in first._backbone.state_dict().items():
            assert torch.equal(value, second._backbone.state_dict()[name]), name

    def test_total_loss_is_the_weighted_sum_of_the_losses_passed(self, crops: ReIDSplit) -> None:
        history = _train(
            _small_module(),
            crops,
            classification_loss=_ConstantLoss(7.0),
            embedding_loss=_ConstantLoss(5.0),
            classification_loss_weight=2.0,
            embedding_loss_weight=3.0,
        )

        assert history[0]["train/loss"] == pytest.approx(29.0)  # 2 x 7 + 3 x 5
        assert history[0]["train/classification_loss"] == pytest.approx(7.0)  # each part is logged before its weight
        assert history[0]["train/embedding_loss"] == pytest.approx(5.0)

    def test_classification_loss_per_sequence_compares_each_crop_with_its_own_sequence(self, tmp_path: Path) -> None:
        crops = _sequence_crops(tmp_path / "crops", {"a": 2, "b": 2})  # 4 identities, 2 in each sequence
        loss = _LogitsShapeLoss()

        _train(
            _small_module(),
            crops,
            identities_per_batch=4,  # a batch of every identity, so it mixes both sequences
            classification_loss=loss,
            classification_loss_per_sequence=True,
        )

        assert loss.shapes == [(4, 2), (4, 2)]  # once per sequence, its 4 crops against its 2 identities

    def test_both_per_sequence_flags_train_together_and_are_recorded(self, tmp_path: Path) -> None:
        # The person alone in sequence a is left out, so the kept people are numbered again: 0 and 1 in b, 2 and 3 in c
        crops = _sequence_crops(tmp_path / "crops", {"a": 1, "b": 2, "c": 2})
        classification_loss, embedding_loss = _LogitsShapeLoss(), _RecordingLoss()

        with pytest.warns(UserWarning, match="Sequences with a single identity .* be left out of training"):
            _train(
                _small_module(),
                crops,
                sample_per_sequence=True,
                classification_loss_per_sequence=True,
                identities_per_batch=4,  # room for every kept identity, so a batch that mixed sequences would show
                steps_per_epoch=4,
                classification_loss=classification_loss,
                embedding_loss=embedding_loss,
                output_dir=tmp_path / "out",
            )

        assert classification_loss.shapes == [(4, 2)] * 4  # once per batch, its 4 crops against its 2 identities
        for batch in embedding_loss.batches:
            assert batch in ({0, 1}, {2, 3})
        config = json.loads((tmp_path / "out" / "training_config.json").read_text(encoding="utf-8"))
        assert config["sample_per_sequence"] is True
        assert config["classification_loss_per_sequence"] is True

    @pytest.mark.parametrize("weight", [0.5, torch.tensor(0.5)], ids=["float", "tensor"])
    def test_classification_loss_per_sequence_accepts_a_loss_with_a_number_as_weight(
        self, tmp_path: Path, weight: float | torch.Tensor
    ) -> None:
        crops = _sequence_crops(tmp_path / "crops", {"a": 2})
        loss = _LogitsShapeLoss()
        loss.weight = weight  # a multiplier of the loss, not class weights

        _train(_small_module(), crops, classification_loss=loss, classification_loss_per_sequence=True)

        assert loss.shapes == [(4, 2)]

    @pytest.mark.parametrize("ignore_index", [[-1], (), torch.tensor([-100, -1])], ids=["list", "empty", "tensor"])
    def test_classification_loss_per_sequence_accepts_custom_loss_with_non_integer_ignore_index(
        self, tmp_path: Path, ignore_index: object
    ) -> None:
        crops = _sequence_crops(tmp_path / "crops", {"a": 2})
        loss = _LogitsShapeLoss()
        loss.ignore_index = ignore_index

        _train(_small_module(), crops, classification_loss=loss, classification_loss_per_sequence=True)

        assert loss.shapes == [(4, 2)]

    @pytest.mark.parametrize(
        ("flag", "consequence"),
        [
            ("sample_per_sequence", "be left out of training"),
            ("classification_loss_per_sequence", "get no classification loss"),
        ],
    )
    def test_warns_of_a_sequence_with_a_single_identity_with_a_per_sequence_flag(
        self, tmp_path: Path, flag: str, consequence: str
    ) -> None:
        crops = _sequence_crops(tmp_path / "crops", {"a": 2, "b": 1})

        with pytest.warns(
            UserWarning, match=rf"Sequences with a single identity .*: b\. Their crops will {consequence}"
        ):
            _train(_small_module(), crops, **{flag: True})

    def test_sample_per_sequence_leaves_out_a_sequence_with_a_single_identity(self, tmp_path: Path) -> None:
        crops = _sequence_crops(tmp_path / "crops", {"a": 2, "b": 1})
        loss = _LogitsShapeLoss()

        with pytest.warns(UserWarning, match="Sequences with a single identity"):
            _train(_small_module(), crops, steps_per_epoch=5, classification_loss=loss, sample_per_sequence=True)

        batch_sizes = [shape[0] for shape in loss.shapes]
        assert batch_sizes == [4] * 5  # 2 crops of each of a's 2 identities, never b's lone identity

    def test_sample_per_sequence_builds_each_batch_from_one_sequence(self, tmp_path: Path) -> None:
        for sequence, track_id in [("a", 1), ("a", 2), ("b", 3), ("b", 4)]:  # labels 0 and 1 in a, 2 and 3 in b
            for frame in range(2):
                write_mot_crop(tmp_path / "crops", sequence, track_id, frame)
        loss = _RecordingLoss()

        # A batch has room for all 4 identities, so one that mixed sequences would hold every label
        _train(
            _small_module(),
            load_identity_folders(tmp_path / "crops"),
            sample_per_sequence=True,
            identities_per_batch=4,
            steps_per_epoch=4,
            embedding_loss=loss,
            output_dir=tmp_path / "out",
        )

        assert len(loss.batches) == 4
        for batch in loss.batches:
            assert batch in ({0, 1}, {2, 3})
        config = json.loads((tmp_path / "out" / "training_config.json").read_text())
        assert config["sample_per_sequence"] is True

    def test_prints_one_line_per_epoch(self, crops: ReIDSplit, capsys: pytest.CaptureFixture[str]) -> None:
        _train(_small_module(), crops, epochs=2, lr=1e-3, verbose=True)

        lines = capsys.readouterr().out.splitlines()

        # a 2-epoch run drops lr to a tenth after epoch 1
        assert [line.split("  ")[:2] for line in lines] == [["epoch 1/2", "lr 1.0e-03"], ["epoch 2/2", "lr 1.0e-04"]]


class TestFreezing:
    """Which layers train: the ``trainable_when_frozen`` layers in the first epochs, every layer after them."""

    def test_frozen_epochs_keep_the_batchnorm_statistics_of_frozen_layers(self, crops: ReIDSplit) -> None:
        model = _osnet()

        _train(model, crops, epochs=2, freeze_backbone_epochs=1)

        assert model._backbone.conv1.bn.num_batches_tracked.item() == 1  # a frozen layer, so it updates in epoch 2 only
        assert model._backbone.fc[1].num_batches_tracked.item() == 2  # OSNet's fc keeps training while frozen

    @pytest.mark.filterwarnings("ignore:freeze_backbone_epochs=1 is at least epochs=1")
    @pytest.mark.parametrize(
        "epochs, conv1_trains",
        [pytest.param(1, False, id="not-in-the-frozen-epoch"), pytest.param(2, True, id="in-the-epoch-after-it")],
    )
    def test_a_frozen_layer_trains_only_after_the_frozen_epochs(
        self, crops: ReIDSplit, epochs: int, conv1_trains: bool
    ) -> None:
        model = _osnet()
        conv1_before = [parameter.detach().clone() for parameter in model._backbone.conv1.parameters()]

        _train(model, crops, epochs=epochs, freeze_backbone_epochs=1)  # conv1 is frozen in epoch 1

        conv1_after = list(model._backbone.conv1.parameters())
        conv1_changed = any(not torch.equal(before, after) for before, after in zip(conv1_before, conv1_after))
        assert conv1_changed == conv1_trains

    @pytest.mark.parametrize("architecture", ["osnet_x0_25", FASTREID_SBS_ARCHITECTURE])
    def test_trainable_when_frozen_names_layers_of_the_architecture(self, architecture: str) -> None:
        backbone = build_architecture(architecture)

        layer_names = {name for name, _ in backbone.named_children()}

        assert set(backbone.trainable_when_frozen) <= layer_names  # a stale name would make train raise

    def test_warns_when_every_epoch_is_frozen(self, crops: ReIDSplit) -> None:
        with pytest.warns(UserWarning, match="trains only the classification layer"):
            _train(_osnet(), crops, epochs=1, freeze_backbone_epochs=1)


class TestValidation:
    """Validation during training, the epoch saved to ``best/`` and the training it doesn't change."""

    @pytest.mark.filterwarnings("ignore:The weights before training scored")  # one step on random crops may score lower
    def test_scores_the_weights_before_training_on_val_data_against_val_gallery(self, crops: ReIDSplit) -> None:
        query = ReIDSplit(image_paths=crops.image_paths[::4], pids=crops.pids[::4], camids=np.zeros(4, dtype=int))
        gallery = ReIDSplit(  # the other 3 crops of each identity, from another camera
            image_paths=[path for index, path in enumerate(crops.image_paths) if index % 4],
            pids=np.repeat([0, 1, 2, 3], 3),
            camids=np.ones(12, dtype=int),
        )
        model = _small_module()
        before_training = model.evaluate(query, gallery, verbose=False).metrics

        history = _train(model, crops, val_data=query, val_gallery=gallery)

        assert history[0] == {
            "epoch": 0,
            **{f"val/{name}": value for name, value in before_training.items()},
            "time": history[0]["time"],
        }

    def test_scores_with_the_val_protocol_passed(self, crops: ReIDSplit, tmp_path: Path) -> None:
        for track_id in (1, 2):
            for frame in (0, 10):
                write_mot_crop(tmp_path / "val", "a", track_id, frame)
        val_crops = load_identity_folders(tmp_path / "val")  # 2 tracks of sequence a, at frames 0 and 10

        history = _train(
            _small_module(),
            crops,
            val_data=val_crops,
            val_protocol=ReassociationProtocol(gap_frames=10, query_stride=10),
        )

        assert list(history[0].keys()) == ["epoch", "val/rank1", "val/mrr", "time"]  # the re-association metrics

    @pytest.mark.parametrize(("checkpoint_metric", "best_epoch"), [("auto", 1), ("rank1", 2)])
    def test_best_holds_the_best_epoch_and_the_model_ends_on_the_last(
        self,
        crops: ReIDSplit,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        checkpoint_metric: str,
        best_epoch: int,
    ) -> None:
        # map, which "auto" means for retrieval, is highest after epoch 1, and rank1 after epoch 2
        weights_after_epoch = _set_validation_scores(monkeypatch, [5.0, 30.0, 8.0, 20.0], rank1=[5.0, 10.0, 30.0, 20.0])
        model = _osnet()

        _train(
            model,
            crops,
            epochs=3,
            output_dir=tmp_path / "out",
            val_data=crops,
            checkpoint_metric=checkpoint_metric,
        )

        best = ReIDModel.from_pretrained(str(tmp_path / "out" / "best"), device="cpu")
        torch.testing.assert_close(best._backbone.state_dict(), weights_after_epoch[best_epoch], rtol=0, atol=0)
        torch.testing.assert_close(model._backbone.state_dict(), weights_after_epoch[3], rtol=0, atol=0)

    def test_a_tie_goes_to_the_later_epoch(
        self, crops: ReIDSplit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        weights_after_epoch = _set_validation_scores(monkeypatch, [5.0, 20.0, 20.0])  # epochs 1 and 2 tie

        _train(_osnet(), crops, epochs=2, output_dir=tmp_path / "out", val_data=crops)

        best = ReIDModel.from_pretrained(str(tmp_path / "out" / "best"), device="cpu")
        torch.testing.assert_close(best._backbone.state_dict(), weights_after_epoch[2], rtol=0, atol=0)

    def test_writes_no_best_without_a_checkpoint_metric(self, crops: ReIDSplit, tmp_path: Path) -> None:
        _train(_small_module(), crops, output_dir=tmp_path / "out", val_data=crops, checkpoint_metric=None)

        assert not (tmp_path / "out" / "best").exists()

    def test_validation_leaves_the_training_of_a_seed_unchanged(self, crops: ReIDSplit, tmp_path: Path) -> None:
        with_validation = _small_module()
        without_validation = copy.deepcopy(with_validation)

        # _HitsProtocol and _RandomLoss both draw from random and numpy, besides torch's draws. With output_dir,
        # validation runs evaluate and then embeds the embeddings plot's crops, so this checks both
        settings = {"epochs": 2, "embedding_loss": _RandomLoss()}
        _train(
            with_validation,
            crops,
            output_dir=tmp_path / "with_validation",
            val_data=crops,
            val_protocol=_HitsProtocol(),
            checkpoint_metric=None,
            **settings,
        )
        _train(without_validation, crops, output_dir=tmp_path / "without_validation", **settings)

        torch.testing.assert_close(
            with_validation._backbone.state_dict(), without_validation._backbone.state_dict(), rtol=0, atol=0
        )

    def test_warns_when_training_made_the_model_worse(
        self, crops: ReIDSplit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        weights_after_epoch = _set_validation_scores(monkeypatch, [50.0, 10.0, 30.0])

        with pytest.warns(UserWarning, match=r"scored val/map 50\.00, higher .* is epoch 2, at 30\.00, saved in best/"):
            _train(_osnet(), crops, epochs=2, output_dir=tmp_path / "out", val_data=crops)

        best = ReIDModel.from_pretrained(str(tmp_path / "out" / "best"), device="cpu")
        torch.testing.assert_close(best._backbone.state_dict(), weights_after_epoch[2], rtol=0, atol=0)

    @pytest.mark.filterwarnings("ignore:The weights before training scored")  # one step on random crops may score lower
    def test_picks_best_epoch_by_named_metric_of_custom_protocol(self, crops: ReIDSplit, tmp_path: Path) -> None:
        history = _train(
            _small_module(),
            crops,
            output_dir=tmp_path / "out",
            val_data=crops,
            val_protocol=_HitsProtocol(),
            checkpoint_metric="hits",
        )

        assert list(history[0]) == ["epoch", "val/hits", "time"]
        assert (tmp_path / "out" / "best").is_dir()

    def test_warns_when_no_epoch_has_comparable_score(
        self,
        crops: ReIDSplit,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _set_validation_scores(monkeypatch, [5.0, math.nan])

        with pytest.warns(UserWarning, match="val/map was NaN after every epoch, .* best/ was not written") as caught:
            _train(_small_module(), crops, output_dir=tmp_path / "out", val_data=crops, verbose=True)

        assert len(caught) == 1  # and none that names a best epoch
        assert "saved in best/" not in capsys.readouterr().out
        assert not (tmp_path / "out" / "best").exists()

    def test_rejects_protocol_that_returns_other_metrics_than_it_names(
        self, crops: ReIDSplit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_HitsProtocol, "metric_names", ("hits", "misses"))

        with pytest.raises(ValueError, match="_HitsProtocol.metric_values returned hits, .* are hits, misses"):
            _train(
                _small_module(),
                crops,
                output_dir=tmp_path / "out",
                val_data=crops,
                val_protocol=_HitsProtocol(),
                checkpoint_metric="hits",
            )

        assert not (tmp_path / "out" / "last").exists()  # found before training
        assert not (tmp_path / "out" / "metrics.csv").exists()

    def test_no_worse_warning_when_best_epoch_ties_score_before_training(
        self, crops: ReIDSplit, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_validation_scores(monkeypatch, [20.0, 20.0])

        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="The weights before training scored")
            _train(_small_module(), crops, val_data=crops)

    def test_verbose_prints_scores_before_training_and_best_epoch(
        self, crops: ReIDSplit, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _set_validation_scores(monkeypatch, [5.0, 30.0, 8.0])

        _train(_small_module(), crops, epochs=2, val_data=crops, verbose=True)

        output = capsys.readouterr().out
        assert "before training  val/map 5.00" in output
        assert "best epoch 1  val/map 30.00" in output

    @pytest.mark.parametrize(
        ("settings", "ignored"),
        [
            (
                {"val_protocol": ReassociationProtocol(), "checkpoint_metric": "mrr"},
                "val_protocol and checkpoint_metric",
            ),
            ({"val_gallery": _missing_crops([0])}, "val_gallery"),
        ],
    )
    def test_warns_that_validation_arguments_without_val_data_are_ignored(
        self, crops: ReIDSplit, settings: dict[str, object], ignored: str
    ) -> None:
        with pytest.warns(UserWarning, match=f"^{ignored} will be ignored without val_data"):
            _train(_small_module(), crops, **settings)

    def test_run_without_validation_arguments_warns_of_none_ignored(self, crops: ReIDSplit) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*will be ignored")
            _train(_small_module(), crops)

    def test_failed_validation_keeps_weights_and_restores_model(
        self, crops: ReIDSplit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        weights_after_epoch = _set_validation_scores(monkeypatch, [5.0, RuntimeError("no scores")])
        model = _osnet()

        with pytest.raises(RuntimeError, match="no scores"):  # after epoch 1, with the backbone frozen
            _train(model, crops, epochs=2, freeze_backbone_epochs=1, output_dir=tmp_path / "out", val_data=crops)

        last = ReIDModel.from_pretrained(str(tmp_path / "out" / "last"), device="cpu")
        torch.testing.assert_close(last._backbone.state_dict(), weights_after_epoch[1], rtol=0, atol=0)
        assert not any(module.training for module in model._backbone.modules())
        assert all(parameter.requires_grad for parameter in model._backbone.parameters())


class TestOutputDir:
    """``output_dir`` holds ``last/``, ``best/``, ``metrics.csv``, ``training_config.json`` and ``embeddings/``."""

    def test_last_reloads_as_the_trained_model(self, run: Run) -> None:
        model, _, output_dir = run

        reloaded = ReIDModel.from_pretrained(str(output_dir / "last"), device="cpu")

        for name, value in model._backbone.state_dict().items():
            assert torch.equal(value, reloaded._backbone.state_dict()[name]), name

    def test_metrics_csv_holds_the_history(self, run: Run) -> None:
        _, history, output_dir = run

        with (output_dir / "metrics.csv").open() as file:
            rows = list(csv.DictReader(file))

        assert [{name: float(value) for name, value in row.items()} for row in rows] == history

    def test_training_config_records_the_run(self, run: Run) -> None:
        _, _, output_dir = run

        config = json.loads((output_dir / "training_config.json").read_text())

        assert config == {
            "architecture": "osnet_x0_25",
            "val_protocol": None,  # a run without val_data
            "val_gallery": None,
            "checkpoint_metric": None,
            "epochs": 2,
            "steps_per_epoch": 4,  # one pass over 16 crops in batches of 2 identities x 2 crops
            "identities_per_batch": 2,
            "crops_per_identity": 2,
            "sample_per_sequence": False,
            "classification_loss_per_sequence": False,
            "lr": 3e-4,
            "warmup_epochs": 0,
            "weight_decay": 5e-4,
            "optimizer": "Adam",
            "optimizer_kwargs": None,
            "lr_scheduler": None,
            "lr_scheduler_kwargs": None,
            "freeze_backbone_epochs": 0,
            "classification_loss": "CrossEntropyLoss()",
            "label_smoothing": 0.1,
            "embedding_loss": "TripletLoss(margin=0.3)",
            "classification_loss_weight": 1.0,
            "embedding_loss_weight": 1.0,
            "augmentations": [
                "RandomHorizontalFlip(p=0.5)",
                "ColorJitter(brightness=(0.8, 1.2), contrast=(0.85, 1.15), saturation=(0.85, 1.15), hue=None)",
                "RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=random, inplace=False)",
            ],
            "num_workers": 0,
            "mixed_precision": False,  # mixed precision runs only on CUDA, and this run is on the CPU
            "seed": 42,
            "num_identities": 4,
            "num_crops": 16,
        }

    def test_metrics_csv_has_every_column_with_validation(self, crops: ReIDSplit, tmp_path: Path) -> None:
        history = _train(_small_module(), crops, output_dir=tmp_path / "out", val_data=crops)

        with (tmp_path / "out" / "metrics.csv").open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        # the row before training has no lr or losses, yet the header lists them for the epochs after it
        assert list(rows[0]) == list(history[1])
        assert [{name: float(value) for name, value in row.items() if value} for row in rows] == history

    def test_failed_validation_keeps_losses_of_its_epoch(
        self, crops: ReIDSplit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        _set_validation_scores(monkeypatch, [5.0, RuntimeError("no scores")])

        with pytest.raises(RuntimeError, match="no scores"):
            _train(_small_module(), crops, epochs=2, output_dir=tmp_path / "out", val_data=crops)

        with (tmp_path / "out" / "metrics.csv").open(encoding="utf-8") as file:
            before_training, first_epoch = csv.DictReader(file)
        assert before_training["epoch"] == "0"
        assert first_epoch["epoch"] == "1"
        assert float(first_epoch["train/loss"]) > 0
        assert first_epoch["val/map"] == ""
        assert "Validation failed after epoch 1/2" in caplog.text

    @pytest.mark.filterwarnings("ignore:The weights before training scored")  # one step on random crops may score lower
    def test_failed_first_epoch_leaves_folder_free_for_another_run(
        self, crops: ReIDSplit, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(FileNotFoundError, match="missing/"):
            _train(
                _small_module(), _missing_crops([0, 0, 1, 1]), output_dir=tmp_path / "out", val_data=crops, verbose=True
            )
        assert capsys.readouterr().out.startswith("before training  val/")  # the scores print before epoch 1 trains
        assert [path.name for path in (tmp_path / "out").iterdir()] == ["training_config.json"]  # and no embeddings/

        _train(_small_module(), crops, output_dir=tmp_path / "out", val_data=crops)

        assert (tmp_path / "out" / "last").is_dir()

    def test_failed_embeddings_plot_keeps_weights(
        self, crops: ReIDSplit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*args: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr("reid.model.save_embeddings_plot", fail)

        with pytest.raises(OSError, match="disk full"):  # at before_training.png, the first plot
            _train(_small_module(), crops, output_dir=tmp_path / "out", val_data=crops)

        assert (tmp_path / "out" / "last" / "weights.safetensors").is_file()

    @pytest.mark.parametrize("with_gallery", [False, True])
    def test_training_config_records_the_validation_settings(
        self, crops: ReIDSplit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_gallery: bool
    ) -> None:
        _set_validation_scores(monkeypatch, [5.0, 10.0], metric="mrr")

        _train(
            _small_module(),
            crops,
            output_dir=tmp_path / "out",
            val_data=crops,
            val_gallery=crops if with_gallery else None,
            val_protocol=ReassociationProtocol(gap_frames=10),
        )

        config = json.loads((tmp_path / "out" / "training_config.json").read_text())
        assert config["val_protocol"] == "ReassociationProtocol(gap_frames=10, query_stride=60, distance='cosine')"
        assert config["val_gallery"] is with_gallery
        assert config["checkpoint_metric"] == "mrr"  # what "auto" means for re-association

    def test_training_config_leaves_out_the_crops_of_a_single_identity_sequence(self, tmp_path: Path) -> None:
        # The folder of the person alone in sequence a sorts first, so that person has ID 0 and the kept ones 1 and 2
        for sequence, track_id in [("a", 1), ("b", 2), ("b", 3)]:
            for frame in range(4):
                write_mot_crop(tmp_path / "crops", sequence, track_id, frame)

        with pytest.warns(UserWarning, match="Sequences with a single identity have no other identity.*: a."):
            _train(
                _small_module(),
                load_identity_folders(tmp_path / "crops"),
                sample_per_sequence=True,
                steps_per_epoch=None,
                output_dir=tmp_path / "out",
            )

        config = json.loads((tmp_path / "out" / "training_config.json").read_text())
        assert config["num_identities"] == 2
        assert config["num_crops"] == 8
        assert config["steps_per_epoch"] == 2  # one pass over 8 crops in batches of 2 identities x 2 crops

    @pytest.mark.parametrize(
        "earlier_file",
        ["last/weights.safetensors", "best/weights.safetensors", "metrics.csv", "embeddings/epoch_01.png"],
    )
    def test_rejects_an_output_dir_holding_another_run(
        self, crops: ReIDSplit, tmp_path: Path, earlier_file: str
    ) -> None:
        earlier = tmp_path / "out" / earlier_file
        earlier.parent.mkdir(parents=True)
        earlier.write_text("earlier run")

        with pytest.raises(ValueError, match="already holds"):
            _train(_osnet(), crops, output_dir=tmp_path / "out")

        files = [
            path.relative_to(tmp_path / "out").as_posix() for path in (tmp_path / "out").rglob("*") if path.is_file()
        ]
        assert files == [earlier_file]
        assert earlier.read_text() == "earlier run"

    def test_last_of_a_model_built_from_a_module_reloads_with_that_module(
        self, crops: ReIDSplit, tmp_path: Path
    ) -> None:
        model = _small_module()
        _train(model, crops, output_dir=tmp_path / "out")

        # last/ records the module's class name, so loading it back takes a module of that class
        reloaded = ReIDModel.from_pretrained(
            str(tmp_path / "out" / "last"), architecture=_small_backbone(), device="cpu"
        )

        assert json.loads((tmp_path / "out" / "last" / "reid_config.json").read_text())["architecture"] == "Sequential"
        for name, value in model._backbone.state_dict().items():
            assert torch.equal(value, reloaded._backbone.state_dict()[name]), name

    def test_last_of_a_model_built_from_a_module_asks_for_that_module(self, crops: ReIDSplit, tmp_path: Path) -> None:
        _train(_small_module(), crops, output_dir=tmp_path / "out")

        with pytest.raises(ValueError, match="built from your own module Sequential"):
            ReIDModel.from_pretrained(str(tmp_path / "out" / "last"), device="cpu")

    @pytest.mark.filterwarnings("ignore:The weights before training scored")  # one step on random crops may score lower
    def test_saves_an_embeddings_plot_before_training_and_after_every_epoch(
        self, crops: ReIDSplit, tmp_path: Path
    ) -> None:
        _train(_small_module(), crops, epochs=2, output_dir=tmp_path / "out", val_data=crops)

        saved = sorted(path.name for path in (tmp_path / "out" / "embeddings").iterdir())
        assert saved == ["before_training.png", "epoch_01.png", "epoch_02.png"]

    def test_verbose_shows_each_embeddings_plot(
        self, crops: ReIDSplit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _set_validation_scores(monkeypatch, [5.0, 30.0])
        monkeypatch.setattr("reid.model.show_in_notebook", lambda path: print(path.name))

        _train(_small_module(), crops, output_dir=tmp_path / "out", val_data=crops, verbose=True)

        # The epoch's line, then its plot
        shown = [line.split("  ")[0] for line in capsys.readouterr().out.splitlines()]
        assert shown == ["before training", "before_training.png", "epoch 1/1", "epoch_01.png", "best epoch 1"]

    def test_saves_no_embeddings_plot_with_plot_identities_0(self, crops: ReIDSplit, tmp_path: Path) -> None:
        _train(_small_module(), crops, output_dir=tmp_path / "out", val_data=crops, plot_identities=0)

        assert not (tmp_path / "out" / "embeddings").exists()

    @pytest.mark.filterwarnings("ignore:The weights before training scored")  # one step on random crops may score lower
    @pytest.mark.parametrize(
        ("junk_pids", "plots"),
        [
            pytest.param({-1}, ["before_training.png", "epoch_01.png"], id="plots-a-single-crop"),
            pytest.param({0}, [], id="no-plots-when-everyone-is-junk"),
        ],
    )
    def test_run_with_one_query_crop_finishes(
        self, crops: ReIDSplit, tmp_path: Path, junk_pids: set[int], plots: list[str]
    ) -> None:
        query = ReIDSplit(
            image_paths=crops.image_paths[:1],
            pids=crops.pids[:1],  # person 0
            camids=np.zeros(1, dtype=int),
            gallery_junk_pids=frozenset(junk_pids),
        )
        # From another camera, since retrieval ranks no gallery crop of the query's person and camera. It keeps the
        # default junk IDs, which are the ones the ranking reads
        gallery = ReIDSplit(image_paths=crops.image_paths[1:], pids=crops.pids[1:], camids=np.ones(15, dtype=int))

        history = _train(_small_module(), crops, output_dir=tmp_path / "out", val_data=query, val_gallery=gallery)

        assert [row["epoch"] for row in history] == [0, 1]
        embeddings_dir = tmp_path / "out" / "embeddings"
        assert embeddings_dir.exists() == bool(plots)
        assert sorted(path.name for path in embeddings_dir.glob("*")) == plots

    @pytest.mark.filterwarnings("ignore:The weights before training scored")  # one step on random crops may score lower
    @pytest.mark.parametrize(
        ("write_crop", "reason"),
        [
            pytest.param(_write_text_as_image, "cannot identify image file", id="not-an-image"),
            pytest.param(_write_broken_png, "broken PNG file", id="broken-png"),
            pytest.param(_write_oversized_png, "exceeds limit", id="oversized"),
            pytest.param(_write_png_with_long_text, "Decompressed data too large", id="long-text"),
        ],
    )
    def test_skips_plots_of_unreadable_crop_that_is_not_scored(
        self, crops: ReIDSplit, tmp_path: Path, write_crop: Callable[[Path], None], reason: str
    ) -> None:
        write_crop(tmp_path / "unreadable.png")
        val_data = _with_unscored_crop(crops, tmp_path / "unreadable.png")

        with pytest.warns(UserWarning, match="plot will be skipped") as caught:
            history = _train(_small_module(), crops, output_dir=tmp_path / "out", val_data=val_data)

        skipped = [warning for warning in caught if "plot will be skipped" in str(warning.message)]
        assert len(skipped) == 2  # before training and after epoch 1
        for warning in skipped:
            assert f"its crop {tmp_path / 'unreadable.png'} can't be read" in str(warning.message)
            assert reason in str(warning.message)
            assert warning.filename == __file__  # it points at the call of train
        assert [row["epoch"] for row in history] == [0, 1]
        assert all("val/map" in row for row in history)
        assert not (tmp_path / "out" / "embeddings").exists()

    def test_other_failure_while_embedding_the_plot_crops_ends_the_run(
        self, crops: ReIDSplit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        Image.new("RGB", (32, 64)).save(tmp_path / "readable.png")
        val_data = _with_unscored_crop(crops, tmp_path / "readable.png")
        extract = ReIDModel.extract_embeddings_from_paths

        def run_out_of_memory(self: ReIDModel, image_paths: list[str], **kwargs: int) -> np.ndarray:
            if str(tmp_path / "readable.png") in image_paths:  # only the plot embeds this crop
                raise RuntimeError("out of memory")
            return extract(self, image_paths, **kwargs)

        monkeypatch.setattr(ReIDModel, "extract_embeddings_from_paths", run_out_of_memory)

        with pytest.raises(RuntimeError, match="out of memory"):
            _train(_small_module(), crops, output_dir=tmp_path / "out", val_data=val_data)

    def test_unreadable_scored_crop_ends_the_run(self, crops: ReIDSplit, tmp_path: Path) -> None:
        write_identity_crops(tmp_path / "val", num_ids=2, num_per=2)
        val_data = load_identity_folders(tmp_path / "val")
        Path(val_data.image_paths[0]).write_text("not an image")

        with pytest.raises(OSError, match="cannot identify image file"):
            _train(_small_module(), crops, output_dir=tmp_path / "out", val_data=val_data)


def _marked_epochs(figure: Figure) -> list[set[float]]:
    """The epochs marked by a dashed vertical line, in each panel of ``figure``."""
    return [{line.get_xdata()[0] for line in axes.lines if line.get_linestyle() == "--"} for axes in figure.axes]


class TestBestEpochMark:
    """``plot_training_history`` marking the epoch ``train`` saved to ``best/``."""

    def test_marks_the_epoch_train_saved_to_best(
        self, crops: ReIDSplit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_validation_scores(monkeypatch, [5.0, 20.0, 20.0, 10.0])  # epochs 1 and 2 tie, so best/ holds epoch 2
        _train(_small_module(), crops, epochs=3, val_data=crops, output_dir=tmp_path / "out")

        figure = plot_training_history(tmp_path / "out")

        assert _marked_epochs(figure) == [{2}, {2}, set()]  # losses, validation and learning rate

    def test_marks_by_the_metric_the_run_picked_best_with(self, tmp_path: Path) -> None:
        output_dir = tmp_path / "out"
        output_dir.mkdir()
        # rank1 peaks at epoch 1 and mrr at epoch 2
        (output_dir / "metrics.csv").write_text(
            "epoch,lr,train/loss,val/rank1,val/mrr\n0,,,50,60\n1,0.0001,2.0,70,75\n2,0.0001,1.0,65,80\n"
        )
        (output_dir / "training_config.json").write_text(json.dumps({"checkpoint_metric": "rank1"}))

        figure = plot_training_history(output_dir)

        assert _marked_epochs(figure) == [{1}, {1}, set()]

    def test_marks_nothing_for_a_run_without_validation(self, run: Run) -> None:
        _, _, output_dir = run

        figure = plot_training_history(output_dir)

        assert _marked_epochs(figure) == [set(), set()]  # losses and learning rate


class TestInputGuards:
    """Arguments that can't work raise before any crop is read."""

    def test_rejects_a_folder_path(self) -> None:
        with pytest.raises(TypeError, match="load_identity_folders"):
            _train(_osnet(), "crops/train")

    def test_rejects_fewer_identities_than_identities_per_batch(self) -> None:
        with pytest.raises(ValueError, match="identities_per_batch=4 needs at least 4 identities.*got 3"):
            _train(_osnet(), _missing_crops([0, 0, 1, 1, 2, 2]), identities_per_batch=4)

    def test_sample_per_sequence_accepts_fewer_identities_than_identities_per_batch(self) -> None:
        crops = _missing_mot_crops({"a": [0, 1, 2, 3]})

        with pytest.raises(FileNotFoundError, match="missing/"):  # it gets past the checks and fails loading a crop
            _train(_small_module(), crops, sample_per_sequence=True, identities_per_batch=8)  # 8 is train's default

    @pytest.mark.parametrize("argument", ["identities_per_batch", "crops_per_identity"])
    def test_batches_need_two_identities_and_two_crops_each(self, argument: str) -> None:
        with pytest.raises(ValueError, match=f"{argument} must be an integer of at least 2"):
            _train(_osnet(), _missing_crops([0, 0, 1, 1]), **{argument: 1})

    def test_rejects_a_negative_plot_identities(self) -> None:
        with pytest.raises(ValueError, match="plot_identities must be an integer of at least 0"):
            _train(_osnet(), _missing_crops([0, 0, 1, 1]), plot_identities=-1)

    def test_rejects_a_scheduler_train_cannot_step(self) -> None:
        with pytest.raises(ValueError, match="lr_scheduler=OneCycleLR can't run in train"):
            _train(_osnet(), _missing_crops([0, 0, 1, 1]), lr_scheduler=OneCycleLR)

    def test_rejects_lr_scheduler_kwargs_without_a_scheduler(self) -> None:
        with pytest.raises(ValueError, match="lr_scheduler_kwargs needs an lr_scheduler"):
            _train(_osnet(), _missing_crops([0, 0, 1, 1]), lr_scheduler_kwargs={"T_max": 3})

    def test_rejects_trainable_when_frozen_naming_a_missing_module(self) -> None:
        model = _small_module()
        model._backbone.trainable_when_frozen = ("fc",)  # an nn.Sequential's children are named "0", "1", ...

        with pytest.raises(ValueError, match=r"trainable_when_frozen names \['fc'\]"):
            _train(model, _missing_crops([0, 0, 1, 1]))

    def test_rejects_augmentations_that_change_the_crop_size(self) -> None:
        with pytest.raises(ValueError, match="augmentations give 32x32 crops, but the model's input size is 64x32"):
            _train(_osnet(), _missing_crops([0, 0, 1, 1]), augmentations=[CenterCrop(32)])

    @pytest.mark.parametrize("argument", ["val_data", "val_gallery"])
    def test_rejects_a_val_data_folder_path(self, argument: str) -> None:
        settings = {"val_data": _missing_crops([0, 0, 1, 1]), argument: "crops/val"}

        with pytest.raises(TypeError, match=f"{argument} must be a ReIDSplit"):
            _train(_osnet(), _missing_crops([0, 0, 1, 1]), **settings)

    @pytest.mark.parametrize(
        ("val_protocol", "message"),
        [
            (ReassociationProtocol, r"such as ReassociationProtocol\(\), not the class itself"),  # no parentheses
            ("retrieval", "val_protocol must be an EvaluationProtocol, .* got str"),
        ],
    )
    def test_rejects_a_val_protocol_passed_as_a_class(self, val_protocol: object, message: str) -> None:
        with pytest.raises(TypeError, match=message):
            _train(
                _osnet(),
                _missing_crops([0, 0, 1, 1]),
                val_data=_missing_crops([0, 0, 1, 1]),
                val_protocol=val_protocol,
            )

    @pytest.mark.parametrize(
        ("val_protocol", "checkpoint_metric", "message"),
        [
            (RetrievalProtocol(), "mAP", "checkpoint_metric='mAP' isn't a metric of RetrievalProtocol"),
            (_Rank1Retrieval(), "auto", "checkpoint_metric='map' isn't a metric of _Rank1Retrieval"),
            (_HitsProtocol(), "auto", 'checkpoint_metric="auto" has no metric for _HitsProtocol'),
        ],
    )
    def test_rejects_a_checkpoint_metric_the_protocol_does_not_report(
        self, val_protocol: EvaluationProtocol, checkpoint_metric: str, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            _train(
                _osnet(),
                _missing_crops([0, 0, 1, 1]),
                val_data=_missing_crops([0, 0, 1, 1]),
                val_protocol=val_protocol,
                checkpoint_metric=checkpoint_metric,
            )

    @pytest.mark.parametrize("flag", ["sample_per_sequence", "classification_loss_per_sequence"])
    def test_rejects_crops_not_named_by_sequence_with_a_per_sequence_flag(self, flag: str) -> None:
        with pytest.raises(ValueError, match="read each crop's sequence from its path"):
            _train(_osnet(), _missing_crops([0, 0, 1, 1]), **{flag: True})  # crops named missing/0.jpg, ...

    @pytest.mark.parametrize("flag", ["sample_per_sequence", "classification_loss_per_sequence"])
    def test_rejects_a_per_sequence_flag_when_no_sequence_has_two_identities(self, flag: str) -> None:
        crops = ReIDSplit(
            image_paths=["missing/a_1/a_000000.jpg", "missing/a_1/a_000001.jpg", "missing/b_2/b_000000.jpg"],
            pids=np.array([0, 0, 1]),  # identity 0 alone in sequence a, identity 1 alone in sequence b
            camids=np.zeros(3, dtype=int),
        )

        with pytest.raises(ValueError, match="need a sequence with at least 2 identities"):
            _train(_osnet(), crops, **{flag: True})

    def test_rejects_a_classification_loss_that_does_not_average_with_classification_loss_per_sequence(self) -> None:
        with pytest.raises(ValueError, match="averages over the crops.*but got reduction='sum'"):
            _train(
                _osnet(),
                _missing_crops([0, 0, 1, 1]),
                classification_loss=nn.CrossEntropyLoss(reduction="sum"),
                classification_loss_per_sequence=True,
            )

    def test_rejects_a_classification_loss_with_class_weights_with_classification_loss_per_sequence(self) -> None:
        with pytest.raises(ValueError, match="needs a classification_loss without class weights"):
            _train(
                _osnet(),
                _missing_crops([0, 0, 1, 1]),
                classification_loss=nn.CrossEntropyLoss(weight=torch.ones(2)),
                classification_loss_per_sequence=True,
            )

    @pytest.mark.parametrize("ignore_index", [0, np.int64(0), torch.tensor(0)], ids=["int", "numpy", "tensor"])
    def test_rejects_a_classification_loss_that_ignores_an_identity_with_classification_loss_per_sequence(
        self, ignore_index: int | np.int64 | torch.Tensor
    ) -> None:
        with pytest.raises(ValueError, match="ignores no identity.*but got ignore_index=0"):
            _train(
                _osnet(),
                _missing_crops([0, 0, 1, 1]),
                classification_loss=nn.CrossEntropyLoss(ignore_index=ignore_index),
                classification_loss_per_sequence=True,
            )

    @pytest.mark.parametrize("flag", ["sample_per_sequence", "classification_loss_per_sequence"])
    def test_rejects_a_per_sequence_flag_when_two_sequences_share_a_person_id(self, flag: str) -> None:
        crops = _missing_mot_crops({"a": [7, 12], "b": [7]})  # such as raw MOT track IDs, which restart per sequence

        with pytest.raises(ValueError, match="person ID 7 has crops in both a and b"):  # not 0, its label in training
            _train(_osnet(), crops, **{flag: True})
