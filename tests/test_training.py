# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""``ReIDModel.train``: the recipe, freezing, the state a run leaves, the output folder, and input guards."""

from __future__ import annotations

import copy
import csv
import json
import random
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.optim.lr_scheduler import (
    ChainedScheduler,
    CyclicLR,
    LRScheduler,
    MultiplicativeLR,
    OneCycleLR,
    ReduceLROnPlateau,
    SequentialLR,
    StepLR,
)
from torchvision.transforms import CenterCrop

from reid import ReIDModel, ReIDPreprocessing, ReIDSplit, load_identity_folders
from reid.architectures import build_architecture
from reid.architectures.fastreid_sbs import FASTREID_SBS_ARCHITECTURE
from reid.training.epoch import set_trainable

from .crop_images import write_identity_crops, write_mot_crop


def _osnet() -> ReIDModel:
    """OSNet x0.25 on 64x32 crops, small enough to train in a test on CPU."""
    return ReIDModel("osnet_x0_25", preprocessing=ReIDPreprocessing(input_size=(64, 32)), device="cpu")


def _small_backbone() -> nn.Sequential:
    """One convolution with an 8-number embedding and no ``trainable_when_frozen``."""
    return nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.AdaptiveAvgPool2d(1), nn.Flatten())


class _OtherSequential(nn.Sequential):
    """A module class of another name than ``nn.Sequential``, built from the same layers."""


def _tied_backbone() -> nn.Sequential:
    """Two convolutions that share one weight tensor."""
    first, second = nn.Conv2d(3, 3, 3), nn.Conv2d(3, 3, 3)
    second.weight = first.weight
    return nn.Sequential(first, second, nn.AdaptiveAvgPool2d(1), nn.Flatten())


def _channels_last_backbone() -> nn.Sequential:
    """``_small_backbone`` in the ``channels_last`` memory format, so its convolution's weight is not contiguous."""
    return _small_backbone().to(memory_format=torch.channels_last)


def _small_module() -> ReIDModel:
    """A model built from ``_small_backbone``, so it has no architecture name."""
    return ReIDModel(_small_backbone(), preprocessing=ReIDPreprocessing(input_size=(64, 32)), device="cpu")


@pytest.fixture
def crops(tmp_path: Path) -> ReIDSplit:
    write_identity_crops(tmp_path / "crops", num_ids=4, num_per=4)
    return load_identity_folders(tmp_path / "crops")


def _missing_crops(pids: list[int]) -> ReIDSplit:
    """A split whose images don't exist, so a check that runs after loading fails differently."""
    return ReIDSplit(
        image_paths=[f"missing/{index}.jpg" for index in range(len(pids))],
        pids=np.array(pids, dtype=int),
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


class _CountingAugmentation(nn.Module):
    """An augmentation that counts its calls and returns the crop unchanged."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, image: Image.Image) -> Image.Image:
        self.calls += 1
        return image


class _RandomDrawsAugmentation(nn.Module):
    """An augmentation that records one draw of ``random`` and one of numpy per crop, and leaves the crop unchanged."""

    def __init__(self) -> None:
        super().__init__()
        self.draws: list[tuple[float, float]] = []

    def forward(self, image: Image.Image) -> Image.Image:
        self.draws.append((random.random(), np.random.rand()))
        return image


class _RecordingSGD(torch.optim.SGD):
    """SGD that keeps a copy of the first parameter's gradient at every step."""

    gradients: list[torch.Tensor]

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        self.gradients.append(self.param_groups[0]["params"][0].grad.clone())
        return super().step(closure)


class _IntegerParameterBackbone(nn.Module):
    """A backbone holding an integer parameter, which can't have a gradient."""

    def __init__(self) -> None:
        super().__init__()
        self.order = nn.Parameter(torch.arange(8).flip(0), requires_grad=False)
        self.features = _small_backbone()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images)[:, self.order]


class _CachingBackbone(nn.Module):
    """A backbone that builds a tensor on its first forward pass and multiplies every embedding by it."""

    def __init__(self) -> None:
        super().__init__()
        self.features = _small_backbone()
        self.scale: torch.Tensor | None = None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.scale is None:
            self.scale = torch.ones(1, 8)
        return self.features(images) * self.scale  # backward() needs the cached tensor


class _ConstantLoss(nn.Module):
    """A loss that is always ``value``, to tell which loss ``train`` used."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return outputs.sum() * 0 + self.value  # tied to the outputs, so train can call backward() on it


class _RecordingLoss(_ConstantLoss):
    """A loss that is always 0 and records which identities each batch holds."""

    def __init__(self) -> None:
        super().__init__(0.0)
        self.batches: list[set[int]] = []

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        self.batches.append(set(labels.tolist()))
        return super().forward(outputs, labels)


class _FailingLoss(nn.Module):
    """A loss that must not be called."""

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        raise AssertionError("a loss with weight 0 was computed")


class _ScaledLoss(nn.Module):
    """Cross-entropy times a learnable ``scale``, so it has a parameter of its own to train."""

    def __init__(self, scale: nn.Parameter | None = None) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(())) if scale is None else scale

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # works as either loss: the embeddings are scored like the classification layer's outputs
        return nn.functional.cross_entropy(outputs, labels) * self.scale


class _DivergingLoss(nn.Module):
    """Cross-entropy on the first call and NaN after it, like a run that diverges in its second one-batch epoch."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        loss = nn.functional.cross_entropy(outputs, labels)
        return loss if self.calls == 1 else loss * float("nan")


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
        "lr_scheduler, lr_scheduler_kwargs, warmup_epochs, expected_lr",
        [
            pytest.param(
                StepLR, {"step_size": 1, "gamma": 0.5}, 2, [0.5, 1, 1, 0.5, 0.25], id="after-a-2-epoch-warmup"
            ),
            pytest.param(
                StepLR,
                {"step_size": 1, "gamma": 0.5},
                0,
                [1, 0.5, 0.25, 0.125, 0.0625],
                id="from-the-first-epoch-without-warmup",
            ),
            pytest.param(
                MultiplicativeLR,
                {"lr_lambda": lambda epoch: 0.5},
                0,
                [1, 0.5, 0.25, 0.125, 0.0625],
                id="multiplicative-without-warmup",
            ),
        ],
    )
    def test_lr_scheduler_takes_over_after_the_warmup(
        self,
        crops: ReIDSplit,
        lr_scheduler: type[LRScheduler],
        lr_scheduler_kwargs: dict[str, object],
        warmup_epochs: int,
        expected_lr: list[float],
    ) -> None:
        history = _train(
            _small_module(),
            crops,
            epochs=5,
            warmup_epochs=warmup_epochs,
            lr=1.0,
            lr_scheduler=lr_scheduler,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
        )

        # each scheduler starts at lr in the first epoch after the warmup, then halves it after every epoch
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

    @pytest.mark.parametrize("argument", ["classification_loss", "embedding_loss"])
    def test_trains_the_parameters_of_a_loss(self, crops: ReIDSplit, argument: str) -> None:
        loss = _ScaledLoss()

        _train(_small_module(), crops, lr=0.1, **{argument: loss})

        assert loss.scale.item() != 1.0

    @pytest.mark.filterwarnings("error:optimizer contains a parameter group with duplicate parameters")
    @pytest.mark.parametrize("same_module", [True, False], ids=["one-loss-passed-twice", "two-sharing-a-parameter"])
    def test_losses_may_share_parameters(self, crops: ReIDSplit, same_module: bool) -> None:
        first = _ScaledLoss()
        second = first if same_module else _ScaledLoss(first.scale)

        _train(_small_module(), crops, lr=0.1, classification_loss=first, embedding_loss=second)

        assert first.scale.item() != 1.0

    def test_trains_a_module_that_caches_a_tensor_on_its_first_pass(self, crops: ReIDSplit) -> None:
        backbone = _CachingBackbone()
        model = ReIDModel(backbone, preprocessing=ReIDPreprocessing(input_size=(64, 32)), device="cpu")
        weight_before = backbone.features[0].weight.detach().clone()

        _train(model, crops)  # train's first pass through the backbone only measures the embedding's length

        assert not torch.equal(weight_before, backbone.features[0].weight)

    def test_history_holds_the_mean_loss_of_the_epochs_batches(self, crops: ReIDSplit) -> None:
        history = _train(
            _small_module(),
            crops,
            steps_per_epoch=3,
            classification_loss=_ConstantLoss(7.0),
            embedding_loss=_ConstantLoss(2.0),
        )

        assert history[0]["train/loss"] == pytest.approx(9.0)
        assert history[0]["train/classification_loss"] == pytest.approx(7.0)
        assert history[0]["train/embedding_loss"] == pytest.approx(2.0)

    @pytest.mark.parametrize("freeze_backbone_epochs", [0, 1])
    def test_trains_a_module_with_an_integer_parameter(self, crops: ReIDSplit, freeze_backbone_epochs: int) -> None:
        backbone = _IntegerParameterBackbone()
        model = ReIDModel(backbone, preprocessing=ReIDPreprocessing(input_size=(64, 32)), device="cpu")
        weight_before = backbone.features[0].weight.detach().clone()

        _train(model, crops, epochs=2, freeze_backbone_epochs=freeze_backbone_epochs)

        assert not torch.equal(weight_before, backbone.features[0].weight)
        assert backbone.order.tolist() == [7, 6, 5, 4, 3, 2, 1, 0]
        assert backbone.features[0].weight.requires_grad
        assert not backbone.training

    def test_each_step_uses_only_its_own_gradients(self, tmp_path: Path) -> None:
        write_identity_crops(tmp_path / "crops", num_ids=2, num_per=2)  # one batch holds every crop
        gradients: list[torch.Tensor] = []
        optimizer = type("RecordingSGD", (_RecordingSGD,), {"gradients": gradients})

        _train(
            _small_module(),
            load_identity_folders(tmp_path / "crops"),
            steps_per_epoch=2,
            lr=0.0,  # so both steps see the same weights as well as the same crops
            optimizer=optimizer,
            augmentations=(),
        )

        first, second = gradients
        assert first.abs().max() > 0
        torch.testing.assert_close(first, second, rtol=1e-3, atol=1e-6)

    def test_an_epoch_has_a_batch_when_the_crops_do_not_fill_one(self, tmp_path: Path) -> None:
        write_identity_crops(tmp_path / "crops", num_ids=2, num_per=1)

        _train(
            _small_module(),
            load_identity_folders(tmp_path / "crops"),
            steps_per_epoch=None,
            output_dir=tmp_path / "out",
        )

        config = json.loads((tmp_path / "out" / "training_config.json").read_text(encoding="utf-8"))
        assert config["steps_per_epoch"] == 1

    def test_seeds_random_and_numpy_for_augmentations_that_use_them(self, crops: ReIDSplit) -> None:
        first, second = _RandomDrawsAugmentation(), _RandomDrawsAugmentation()

        for augmentation in (first, second):
            _train(_small_module(), crops, augmentations=[augmentation])

        # the batch's 4 crops; draws before them come from the crop-size probe, before train seeds
        assert len(first.draws) >= 4
        assert first.draws[-4:] == second.draws[-4:]

    def test_augments_every_crop_it_trains_on(self, crops: ReIDSplit) -> None:
        augmentation = _CountingAugmentation()

        _train(_small_module(), crops, epochs=2, augmentations=[augmentation])

        assert augmentation.calls == 9  # 2 epochs x 1 batch x 4 crops, and 1 probe of the crop size before training

    def test_skips_junk_images_with_a_warning(self, crops: ReIDSplit, tmp_path: Path) -> None:
        with_junk = ReIDSplit(
            image_paths=[*crops.image_paths, "missing/junk-0.jpg", "missing/junk-1.jpg"],  # loading one would raise
            pids=np.append(crops.pids, [-1, -1]),
            camids=np.append(crops.camids, [0, 0]),
        )

        with pytest.warns(UserWarning, match="Skipping 2 of the 18 images, whose person IDs -1") as warned:
            _train(_small_module(), with_junk, steps_per_epoch=None, output_dir=tmp_path / "out")

        config = json.loads((tmp_path / "out" / "training_config.json").read_text())
        assert (config["num_identities"], config["num_crops"], config["steps_per_epoch"]) == (4, 16, 4)
        assert [warning.filename for warning in warned if "Skipping" in str(warning.message)] == [__file__]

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

    @pytest.mark.filterwarnings("ignore:freeze_backbone_epochs=1 is at least epochs=1")
    @pytest.mark.parametrize("frozen_epochs", [0, 1], ids=["every-layer-trains", "frozen-backbone"])
    @pytest.mark.parametrize(
        "unused",
        [["classification_loss"], ["embedding_loss"], ["classification_loss", "embedding_loss"]],
        ids=["classification", "embedding", "both"],
    )
    def test_a_loss_with_weight_0_is_not_computed(
        self, crops: ReIDSplit, unused: list[str], frozen_epochs: int
    ) -> None:
        settings: dict[str, object] = {name: _FailingLoss() for name in unused}
        settings.update({f"{name}_weight": 0.0 for name in unused})

        history = _train(_small_module(), crops, freeze_backbone_epochs=frozen_epochs, **settings)

        assert [history[0][f"train/{name}"] for name in unused] == [0.0] * len(unused)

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

    @pytest.mark.parametrize(
        "dtype, can_train",
        [
            pytest.param(torch.float32, True, id="float"),
            pytest.param(torch.complex64, True, id="complex"),
            pytest.param(torch.int64, False, id="integer"),
            pytest.param(torch.bool, False, id="boolean"),
        ],
    )
    def test_only_parameters_that_take_gradients_are_made_trainable(self, dtype: torch.dtype, can_train: bool) -> None:
        parameter = nn.Parameter(torch.ones(2, dtype=dtype), requires_grad=False)

        set_trainable(parameter, True)

        assert parameter.requires_grad is can_train

    def test_warns_when_every_epoch_is_frozen(self, crops: ReIDSplit) -> None:
        with pytest.warns(UserWarning, match="trains only the classification layer"):
            _train(_osnet(), crops, epochs=1, freeze_backbone_epochs=1)


class TestOutputDir:
    """``output_dir`` holds ``last/``, ``metrics.csv`` and ``training_config.json``."""

    def test_last_reloads_as_the_trained_model(self, run: Run) -> None:
        model, _, output_dir = run

        reloaded = ReIDModel.from_pretrained(str(output_dir / "last"), device="cpu")

        for name, value in model._backbone.state_dict().items():
            assert torch.equal(value, reloaded._backbone.state_dict()[name]), name

    def test_a_nan_loss_raises_before_it_replaces_last(self, crops: ReIDSplit, tmp_path: Path) -> None:
        model = _small_module()
        one_epoch = copy.deepcopy(model)
        _train(one_epoch, crops, classification_loss=_DivergingLoss())

        with pytest.raises(RuntimeError, match="in epoch 2"):
            _train(model, crops, epochs=2, output_dir=tmp_path / "out", classification_loss=_DivergingLoss())

        reloaded = ReIDModel.from_pretrained(
            str(tmp_path / "out" / "last"), architecture=_small_backbone(), device="cpu"
        )
        for name, value in one_epoch._backbone.state_dict().items():
            assert torch.equal(value, reloaded._backbone.state_dict()[name]), name
        assert len((tmp_path / "out" / "metrics.csv").read_text().splitlines()) == 2  # the header and epoch 1

    @pytest.mark.parametrize("build", [_tied_backbone, _channels_last_backbone], ids=["tied", "channels-last"])
    def test_saves_tied_and_non_contiguous_weights(self, build: Callable[[], nn.Module], tmp_path: Path) -> None:
        model = ReIDModel(build(), preprocessing=ReIDPreprocessing(input_size=(64, 32)), device="cpu")

        model.save(str(tmp_path / "out"))

        reloaded = ReIDModel.from_pretrained(str(tmp_path / "out"), architecture=build(), device="cpu")
        for name, value in model._backbone.state_dict().items():
            assert torch.equal(value, reloaded._backbone.state_dict()[name]), name

    def test_a_save_that_fails_part_way_leaves_the_earlier_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = _small_module()
        model.save(str(tmp_path / "out"))
        earlier = {path.name: path.read_bytes() for path in (tmp_path / "out").iterdir()}
        with torch.no_grad():
            model._backbone[0].weight += 1  # so the second save has other weights to write

        def fail(*args: object, **kwargs: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr("reid.model.save_model_config", fail)  # called after the weights are written
        with pytest.raises(OSError, match="disk full"):
            model.save(str(tmp_path / "out"))

        assert {path.name: path.read_bytes() for path in (tmp_path / "out").iterdir()} == earlier

    @pytest.mark.filterwarnings("ignore:Partial load")
    def test_a_module_of_the_recorded_class_must_match_every_weight(self, tmp_path: Path) -> None:
        _small_module().save(str(tmp_path))
        larger = nn.Sequential(*_small_backbone(), nn.Linear(8, 8))  # the file holds 7 of its 9 tensors

        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Overriding architecture")
            with pytest.raises(ValueError, match=r"matched only 7 of 9 weight tensors \(required >= 100%\)"):
                ReIDModel.from_pretrained(str(tmp_path), architecture=larger, device="cpu")

    @pytest.mark.filterwarnings("ignore:Partial load")
    def test_a_module_of_another_class_overrides_the_recorded_one(self, tmp_path: Path) -> None:
        saved = _small_module()
        saved.save(str(tmp_path))
        larger = _OtherSequential(*_small_backbone(), nn.Linear(8, 8))

        with pytest.warns(UserWarning, match="Overriding architecture 'Sequential'"):
            reloaded = ReIDModel.from_pretrained(str(tmp_path), architecture=larger, device="cpu")

        # an override needs only half of the weights, so the file's tensors load beside the extra layer
        for name, value in saved._backbone.state_dict().items():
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
            "epochs": 2,
            "steps_per_epoch": 4,  # one pass over 16 crops in batches of 2 identities x 2 crops
            "identities_per_batch": 2,
            "crops_per_identity": 2,
            "sample_per_sequence": False,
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

    def test_training_config_leaves_out_the_crops_of_a_single_identity_sequence(self, tmp_path: Path) -> None:
        # The folder of the person alone in sequence a sorts first, so that person has ID 0 and the kept ones 1 and 2
        for sequence, track_id in [("a", 1), ("b", 2), ("b", 3)]:
            for frame in range(4):
                write_mot_crop(tmp_path / "crops", sequence, track_id, frame)

        with pytest.warns(UserWarning, match="Sequences with a single identity will be left out.*: a."):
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

    @pytest.mark.parametrize("earlier_file", ["last/weights.safetensors", "metrics.csv"])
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


class TestInputGuards:
    """Arguments that can't work raise before any crop is read."""

    def test_rejects_a_folder_path(self) -> None:
        with pytest.raises(TypeError, match="load_identity_folders"):
            _train(_osnet(), "crops/train")

    @pytest.mark.filterwarnings("ignore:Skipping 2 of the 8 images")
    @pytest.mark.parametrize(
        "pids, found",
        [
            pytest.param([0, 0, 1, 1, 2, 2], 3, id="too-few"),
            pytest.param([0, 0, 1, 1, 2, 2, -1, -1], 3, id="too-few-once-junk-is-skipped"),
            pytest.param([], 0, id="empty-split"),
        ],
    )
    def test_rejects_fewer_identities_than_identities_per_batch(self, pids: list[int], found: int) -> None:
        with pytest.raises(ValueError, match=f"identities_per_batch=4 needs at least 4 identities.*got {found}"):
            _train(_osnet(), _missing_crops(pids), identities_per_batch=4)

    def test_sample_per_sequence_accepts_fewer_identities_than_identities_per_batch(self) -> None:
        crops = _missing_mot_crops({"a": [0, 1, 2, 3]})

        with pytest.raises(FileNotFoundError, match="missing/"):  # it gets past the checks and fails loading a crop
            _train(_small_module(), crops, sample_per_sequence=True, identities_per_batch=8)  # 8 is train's default

    @pytest.mark.parametrize(
        "argument, value, expected",
        [
            ("identities_per_batch", 1, "an integer of at least 2"),
            ("crops_per_identity", 1, "an integer of at least 2"),
            ("epochs", 0, "a positive integer"),
            ("steps_per_epoch", 0, "a positive integer"),
            ("warmup_epochs", -1, "an integer of at least 0"),
            ("freeze_backbone_epochs", -1, "an integer of at least 0"),
        ],
    )
    def test_rejects_a_count_below_its_minimum(self, argument: str, value: int, expected: str) -> None:
        with pytest.raises(ValueError, match=f"{argument} must be {expected}"):
            _train(_osnet(), _missing_crops([0, 0, 1, 1]), **{argument: value})

    @pytest.mark.parametrize("lr_scheduler", [OneCycleLR, ReduceLROnPlateau, CyclicLR, ChainedScheduler, SequentialLR])
    def test_rejects_a_scheduler_train_cannot_step(self, lr_scheduler: type) -> None:
        with pytest.raises(ValueError, match=f"lr_scheduler={lr_scheduler.__name__} can't run in train"):
            _train(_osnet(), _missing_crops([0, 0, 1, 1]), lr_scheduler=lr_scheduler)

    @pytest.mark.parametrize(
        "lr_scheduler",
        [MultiplicativeLR, type("UserScheduler", (MultiplicativeLR,), {})],
        ids=["multiplicative", "subclass"],
    )
    def test_rejects_multiplicative_lr_after_a_warmup(self, lr_scheduler: type[LRScheduler]) -> None:
        with pytest.raises(ValueError, match="warmup_epochs=0, or pass LambdaLR with the cumulative factor"):
            _train(
                _osnet(),
                _missing_crops([0, 0, 1, 1]),
                warmup_epochs=1,
                lr_scheduler=lr_scheduler,
                lr_scheduler_kwargs={"lr_lambda": lambda epoch: 0.5},
            )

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

    def test_rejects_crops_not_named_by_sequence_with_sample_per_sequence(self) -> None:
        with pytest.raises(ValueError, match="sample_per_sequence=True reads each crop's sequence from its path"):
            _train(_osnet(), _missing_crops([0, 0, 1, 1]), sample_per_sequence=True)  # crops named missing/0.jpg, ...

    def test_rejects_sample_per_sequence_when_no_sequence_has_two_identities(self) -> None:
        crops = ReIDSplit(
            image_paths=["missing/a_1/a_000000.jpg", "missing/a_1/a_000001.jpg", "missing/b_2/b_000000.jpg"],
            pids=np.array([0, 0, 1]),  # identity 0 alone in sequence a, identity 1 alone in sequence b
            camids=np.zeros(3, dtype=int),
        )

        with pytest.raises(ValueError, match="needs a sequence with at least 2 identities"):
            _train(_osnet(), crops, sample_per_sequence=True)

    def test_rejects_sample_per_sequence_when_two_sequences_share_a_person_id(self) -> None:
        crops = _missing_mot_crops({"a": [7, 12], "b": [7]})  # such as raw MOT track IDs, which restart per sequence

        with pytest.raises(ValueError, match="person ID 7 has crops in both a and b"):  # not 0, its label in training
            _train(_osnet(), crops, sample_per_sequence=True)
