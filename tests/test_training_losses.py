# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""``TripletLoss``: batch-hard mining on embeddings scaled to length 1, and the classification loss per sequence."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from reid.training.losses import TripletLoss, _ClassificationLossPerSequence


class _OneLoss(nn.Module):
    """A loss that is always 1, even on a single class, to tell which crops it was called on."""

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return logits.sum() * 0 + 1.0


def test_loss_uses_the_farthest_positive() -> None:
    axes = torch.eye(4)
    embeddings = torch.cat([axes, -axes])  # +x, +y, +z, +w, then -x, -y, -z, -w
    labels = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])  # person 0 on a square in the x-y plane, person 1 in z-w

    loss = TripletLoss(margin=0.3)(embeddings, labels)

    # For every crop, the opposite corner of its square is 2 away and the neighbours sqrt(2), and the other
    # person's square is at right angles, so all of its crops are sqrt(2) away
    farthest_positive = 2.0
    nearest_negative = 2**0.5
    assert loss.item() == pytest.approx(0.3 + farthest_positive - nearest_negative)


def test_loss_uses_the_nearest_negative() -> None:
    # Person 0 sits at 0 and 180 degrees on the unit circle, and person 1 at 60 and 240 degrees
    embeddings = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.5, 3**0.5 / 2], [-0.5, -(3**0.5) / 2]])
    labels = torch.tensor([0, 0, 1, 1])

    loss = TripletLoss(margin=0.3)(embeddings, labels)

    # For every crop, its positive is across the circle, 2 away, and the other person's crops are 60 degrees
    # away at 1 (an equilateral triangle with the centre) and 120 degrees away at sqrt(3)
    farthest_positive = 2.0
    nearest_negative = 1.0
    assert loss.item() == pytest.approx(0.3 + farthest_positive - nearest_negative)


def test_loss_ignores_the_length_of_the_embeddings() -> None:
    embeddings = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])  # length 1
    labels = torch.tensor([0, 0, 1, 1])
    longer = embeddings * torch.tensor([[2.0], [3.0], [4.0], [5.0]])  # same directions, lengths 2 to 5

    triplet_loss = TripletLoss(margin=0.3)

    assert triplet_loss(longer, labels).item() == pytest.approx(triplet_loss(embeddings, labels).item())


def test_loss_is_zero_when_every_negative_is_beyond_the_margin() -> None:
    # Positives are 0.63 apart and the nearest negative is 1.9 away, more than 0.63 + 0.3.
    embeddings = torch.tensor([[1.0, 0.0], [0.8, 0.6], [-1.0, 0.0], [-0.8, -0.6]])
    labels = torch.tensor([0, 0, 1, 1])

    loss = TripletLoss(margin=0.3)(embeddings, labels)

    assert loss.item() == 0.0


def test_loss_per_sequence_compares_each_crop_with_the_identities_of_its_sequence() -> None:
    logits = torch.tensor([[2.0, 0.5, -1.0, 4.0], [0.0, 1.0, 3.0, -2.0], [1.5, -0.5, 0.5, 2.5]], requires_grad=True)
    labels = torch.tensor([0, 2, 3])
    sequence_to_identities = {"b": [3, 1], "a": [2, 0]}  # each sequence's identities listed out of order
    loss_function = nn.CrossEntropyLoss(label_smoothing=0.1)

    loss = _ClassificationLossPerSequence(loss_function, sequence_to_identities)(logits, labels)
    loss.backward()

    # The 2 crops of sequence a against identities 0 and 2, and the crop of b against 1 and 3, where 3 is the second
    reference_logits = logits.detach().clone().requires_grad_()
    sequence_a = loss_function(reference_logits[:2][:, [0, 2]], torch.tensor([0, 1]))
    sequence_b = loss_function(reference_logits[2:][:, [1, 3]], torch.tensor([1]))
    reference = (2 * sequence_a + 1 * sequence_b) / 3
    reference.backward()
    assert loss.item() == pytest.approx(reference.item())
    torch.testing.assert_close(logits.grad, reference_logits.grad)


def test_loss_per_sequence_skips_the_crops_of_a_sequence_with_a_single_identity() -> None:
    logits = torch.zeros(3, 3)
    labels = torch.tensor([0, 1, 2])  # identities 0 and 1 are in sequence a, 2 is alone in b

    loss = _ClassificationLossPerSequence(_OneLoss(), {"a": [0, 1], "b": [2]})(logits, labels)

    assert loss.item() == pytest.approx(2 / 3)  # the 2 crops of a give 1 each, the crop of b none, over 3 crops


def test_loss_per_sequence_is_zero_and_backpropagates_when_no_crop_has_another_identity() -> None:
    logits = torch.ones(3, 4, requires_grad=True)
    labels = torch.tensor([2, 2, 3])  # identities 2 and 3 are each alone in sequences b and c

    loss = _ClassificationLossPerSequence(nn.CrossEntropyLoss(), {"a": [0, 1], "b": [2], "c": [3]})(logits, labels)
    loss.backward()

    assert loss.item() == 0.0
    assert torch.all(logits.grad == 0)
