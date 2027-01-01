# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Losses for re-ID training, on the embeddings and on the classification logits within each sequence."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class TripletLoss(nn.Module):
    """Batch-hard triplet loss on embeddings scaled to length 1.

    For each crop in the batch, the hardest positive is the farthest crop of the same person and the hardest negative
    the nearest crop of another person, by Euclidean distance. The loss is the batch mean of
    ``max(0, margin + positive_distance - negative_distance)``.

    Loss from:
        Hermans et al. *In Defense of the Triplet Loss for Person Re-Identification*. arXiv:1703.07737, 2017.

    Args:
        margin: How much nearer the hardest positive must be than the hardest negative.
    """

    def __init__(self, margin: float = 0.3) -> None:
        super().__init__()
        self.margin = margin

    def extra_repr(self) -> str:
        return f"margin={self.margin}"

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute the loss for a batch.

        Args:
            embeddings: Embeddings of shape ``(B, D)``.
            labels: Class of each embedding, shape ``(B,)``.

        Returns:
            Scalar loss.
        """
        embeddings = F.normalize(embeddings, dim=1)
        distances = torch.cdist(embeddings, embeddings).clamp(min=1e-12)
        same_person = labels.unsqueeze(0) == labels.unsqueeze(1)
        hardest_positive = torch.where(same_person, distances, 0.0).max(dim=1).values
        hardest_negative = torch.where(same_person, float("inf"), distances).min(dim=1).values
        return F.relu(self.margin + hardest_positive - hardest_negative).mean()


class _ClassificationLossPerSequence(nn.Module):
    """A classification loss that compares each crop only with the identities of the crop's own sequence.

    For each sequence in the batch, ``loss`` is called on that sequence's crops, with the logits of that sequence's
    identities only, and each crop's label replaced by its ID inside the sequence, numbered from 0. So ``loss`` can't
    refer to an identity by its label, such as with an ``ignore_index`` of 0 or more.
    The result is the mean of these losses weighted by each sequence's number of crops, so ``loss`` must average over
    its crops. The crops of a sequence with a single identity are skipped, so they give no classification loss but
    still count in the mean.

    Args:
        loss: Classification loss called as ``loss(logits, labels)``.
        sequence_to_identities: The identities of each sequence, keyed by the sequence's name.
    """

    def __init__(self, loss: nn.Module, sequence_to_identities: dict[str, list[int]]) -> None:
        super().__init__()
        self.loss = loss
        # Each identity's sequence number, to group a batch's crops by sequence
        num_identities = sum(len(identities) for identities in sequence_to_identities.values())
        sequence_number = torch.empty(num_identities, dtype=torch.long)
        for number, identities in enumerate(sequence_to_identities.values()):
            sequence_number[identities] = number
        self.register_buffer("sequence_number", sequence_number)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute the loss for a batch.

        Args:
            logits: The classification head's logits, shape ``(B, C)``, one column per identity.
            labels: Identity of each crop, shape ``(B,)``.

        Returns:
            Scalar loss.
        """
        crop_sequence_number = self.sequence_number[labels]
        # Tied to the logits so a batch with no loss still backpropagates, in float32 so a float16 sum can't overflow
        total = logits.float().sum() * 0.0
        for number in crop_sequence_number.unique():
            in_sequence = crop_sequence_number == number
            identities = torch.nonzero(self.sequence_number == number).squeeze(1)
            # A crop of a sequence with a single identity has no other identity to be compared with
            if len(identities) == 1:
                continue
            # The logits of this sequence's crops for this sequence's identities only, so the other identities'
            # logits get no gradient from these crops
            sequence_logits = logits[in_sequence][:, identities]
            # nonzero lists this sequence's identities in ascending order, so searchsorted finds each crop's identity
            # among them, and its position there is the crop's label once the logits are cut to them
            sequence_labels = torch.searchsorted(identities, labels[in_sequence])
            # loss averages over this sequence's crops, so weight it by their number to average over the whole batch
            total = total + in_sequence.sum() * self.loss(sequence_logits, sequence_labels)
        return total / len(labels)
