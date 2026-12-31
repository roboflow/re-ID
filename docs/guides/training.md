---
title: Train a Re-ID model
description: Fine-tune a Re-ID model on crops of your own objects, validate it during training, keep the best epoch, and watch the embeddings separate.
---

# Train a model

A pretrained model knows what people look like in general, but not the objects in your footage, which often look alike and appear under the same camera. Fine-tuning on crops from that footage teaches the model the differences that matter there, so a search finds the same object in your gallery, or a tracker keeps identities through crossings and occlusions. `ReIDModel.train` fine-tunes a model on crops whose identities you know, and given validation crops it scores the model after every epoch and keeps the epoch that scored highest. To train on crops cut from tracking video, read this guide first, then [Train a model for tracking](training-for-tracking.md).

**What you'll learn:**

- How to fine-tune a model on crops of known identities
- How training batches are sampled, and which hyperparameters to choose
- Why to start from a pretrained model
- How to read the training output and choose the best checkpoint

---

## Install

```bash
pip install reid
```

!!! note "Not every version has `train`"

    `train` needs a release newer than 0.1.0. Until one is out, install `reid` from GitHub:

    ```bash
    pip install git+https://github.com/roboflow/re-ID.git
    ```

    If you already have `reid`, run `pip uninstall -y reid` first. The code on GitHub is still numbered 0.1.0, so pip would keep the copy you have.

---

## Quickstart

Load the training and validation crops with `load_identity_folders`, start from a pretrained model, train with a validation set and an output folder, and load the best epoch when training ends.

```python
from reid import ReIDModel, load_identity_folders

train_crops = load_identity_folders("/path/to/train")
val_crops = load_identity_folders("/path/to/val")

model = ReIDModel.from_pretrained("osnet_x1_0_msmt17_combineall")
history = model.train(train_crops, output_dir="runs/my_run", val_data=val_crops)

best_model = ReIDModel.from_pretrained("runs/my_run/best")
```

The best epoch loads like any [saved model](loading.md), and `extract_embeddings` and `evaluate` work on it the same way.

To run these steps end to end on Market-1501, open the [training tutorial](https://colab.research.google.com/github/roboflow/re-ID/blob/main/docs/cookbooks/how-to-train-reid-model.ipynb) in Colab.

## Prepare the crops

Load your crops with `load_identity_folders`, laid out as in [Evaluate a model](evaluation.md#evaluate-on-a-benchmark-or-your-own-images), or a benchmark's training split with its loader, such as `load_market1501_train` or `load_msmt17_train`. Keep apart a training set, a validation set and a test set, with no identity in more than one of them, so the scores measure the model on objects it never learned.

A benchmark often comes without a validation split, as Market-1501 does. To hold out every image of a number of people as a validation set, so no person is in both, use `train_val_split`:

```python
from reid import load_market1501_train

market_train = load_market1501_train("/path/to/Market-1501")
train_crops, val_crops = market_train.train_val_split(num_val_identities=100, seed=42)
```

## Sample the training batches

Each batch picks `identities_per_batch` different identities uniformly at random, then `crops_per_identity` crops of each, repeating crops when an identity has fewer. To learn correctly, the triplet loss needs to see other crops of the same identity in the batch, to pull them together, and crops of other identities, to push them apart. A batch of random crops from a large set would almost never hold two crops of the same identity.

```python
history = model.train(train_crops, val_data=val_crops, identities_per_batch=8, crops_per_identity=4)
```

More identities per batch give each crop more identities to be separated from, and more crops per identity show each one in more poses and light. Both cost memory, since a batch holds `identities_per_batch * crops_per_identity` crops.

An epoch is as many batches as the crops fill, so it draws about as many crops as the set holds. Within an epoch, an identity's crops are drawn in a shuffled order without repeats, and reshuffled once fewer than `crops_per_identity` are left. Since identities are drawn uniformly rather than by how many crops they have, an identity with many crops may not get through all of them in an epoch, and one with few might go through its crops more than once. Re-ID datasets are usually small enough for epochs of that size, such as the 12,936 training images of 751 people in Market-1501.

## Start from a pretrained model

Fine-tune a pretrained model rather than training one from scratch. Models like `osnet_x1_0_msmt17_combineall` have already learned what tells people apart, in its case from MSMT17's 126,441 images of 4,101 people, so training only has to adapt them to yours. It is one example, and a backbone pretrained on another dataset gives the same head start. Transfer learning pays off most with larger models trained on larger datasets.

```python
model = ReIDModel.from_pretrained("osnet_x1_0_msmt17_combineall")  # pretrained weights
model = ReIDModel("osnet_x1_0")  # random weights, to train from scratch
```

![Training loss and validation mAP of OSNet x1.0 on Market-1501, started from osnet_x1_0_msmt17_combineall and from random weights](../assets/training/market1501-pretrained-vs-random.png)

Started from `osnet_x1_0_msmt17_combineall`, OSNet x1.0 reaches 94.3 validation mAP by epoch 5. From random weights it only passes 90 at epoch 31, and it ends lower. On the Market-1501 test split, after the same 40 epochs, the pretrained model scores 93.9 Rank-1 and 85.0 mAP, and the one trained from random weights 81.7 and 62.8.

To let the new classification layer settle before it changes the pretrained features, `freeze_backbone_epochs` trains only the last layers for the first epochs. Training from scratch has no pretrained features to protect, so set `freeze_backbone_epochs=0`:

```python
model = ReIDModel("osnet_x1_0")
history = model.train(train_crops, val_data=val_crops, freeze_backbone_epochs=0)
```

## Choose the hyperparameters

The defaults train a pretrained OSNet well, so start with them and change one setting at a time, comparing runs on the validation score.

| Parameter                             | What it sets                                      | When to change it                                                                                               |
| :------------------------------------ | :------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------- |
| `epochs`                              | Number of epochs                                  | Raise it while the validation score still rises at the end of a run                                             |
| `steps_per_epoch`                     | Batches per epoch                                 | Set it when an epoch over the whole set takes too long to validate often                                        |
| `lr`                                  | Learning rate after the warmup                    | Lower it when the loss jumps or validation drops early                                                          |
| `warmup_epochs`                       | Epochs the learning rate takes to reach `lr`      | Raise it when the first epochs are unstable                                                                     |
| `lr_scheduler`, `lr_scheduler_kwargs` | How the learning rate changes after the warmup    | Pass a scheduler from `torch.optim.lr_scheduler` that steps once per epoch, to replace the default drops        |
| `optimizer`, `optimizer_kwargs`       | The optimizer and its settings                    | Pass another `torch.optim` optimizer that takes `lr` and `weight_decay`, such as `SGD` with `{"momentum": 0.9}` |
| `weight_decay`                        | The optimizer's weight decay                      | Raise it when the model overfits the training identities                                                        |
| `freeze_backbone_epochs`              | Epochs that train only the last layers            | Set it to `0` to train from scratch                                                                             |
| `classification_loss`                 | Loss on the classification of training identities | Pass another loss, such as `CrossEntropyLoss` with other `label_smoothing`                                      |
| `embedding_loss`                      | Loss on the embeddings                            | Raise the `TripletLoss` margin to push identities further apart                                                 |
| `classification_loss_weight`          | How much the classification loss counts           | Set it to `0` to train with the embedding loss alone                                                            |
| `embedding_loss_weight`               | How much the embedding loss counts                | Set it to `0` to train with the classification loss alone                                                       |
| `augmentations`                       | Random changes applied to each training crop      | Add or remove `torchvision.transforms` to match the variation in your footage                                   |
| `num_workers`                         | Processes that load and augment crops             | Raise it when the GPU waits for data                                                                            |

After the warmup, the learning rate drops to a tenth three quarters of the way through the run and again at seven eighths, which is where the last gains in the [training output](#validate-and-read-the-training-output) come from. `train` builds the optimizer and the scheduler itself and steps the scheduler once per epoch, with no score, so it raises an error for `ReduceLROnPlateau`, `OneCycleLR`, `CyclicLR`, `ChainedScheduler` and `SequentialLR`. To use another schedule, pass the scheduler class and its arguments:

```python
from torch.optim.lr_scheduler import CosineAnnealingLR

history = model.train(train_crops, epochs=20, lr_scheduler=CosineAnnealingLR, lr_scheduler_kwargs={"T_max": 15})
```

`train` builds the optimizer with `lr` and `weight_decay` and steps it without a closure, so `LBFGS`, for example, doesn't work.

## Validate and read the training output

With `val_data`, `train` scores the model with `evaluate` before training and after every epoch, and with `output_dir` it saves the epoch with the highest score to `best/`. By default it scores with `RetrievalProtocol`, as in [Evaluate a model](evaluation.md), and keeps the epoch with the highest mAP. `val_protocol` and `checkpoint_metric` choose another protocol or metric.

Each epoch prints one line with its learning rate, losses and validation scores, after a line with the scores before training, and the run ends with the epoch it saved to `best/`:

```text
before training  val/map 76.45  val/rank1 98.00  val/rank5 98.00  val/rank10 99.00  val/minp 33.07
epoch 1/40  lr 6.0e-05  train/loss 6.73  train/classification_loss 6.41  train/embedding_loss 0.31  val/map 78.10  val/rank1 96.00  val/rank5 99.00  val/rank10 99.00  val/minp 34.48
epoch 2/40  lr 1.2e-04  train/loss 6.01  train/classification_loss 5.73  train/embedding_loss 0.29  val/map 79.89  val/rank1 98.00  val/rank5 99.00  val/rank10 99.00  val/minp 39.30
epoch 3/40  lr 1.8e-04  train/loss 5.04  train/classification_loss 4.79  train/embedding_loss 0.26  val/map 82.12  val/rank1 98.00  val/rank5 98.00  val/rank10 99.00  val/minp 45.01
epoch 4/40  lr 2.4e-04  train/loss 3.89  train/classification_loss 3.74  train/embedding_loss 0.15  val/map 92.64  val/rank1 99.00  val/rank5 100.00  val/rank10 100.00  val/minp 73.68
...
epoch 39/40  lr 3.0e-06  train/loss 1.13  train/classification_loss 1.11  train/embedding_loss 0.02  val/map 96.96  val/rank1 99.00  val/rank5 100.00  val/rank10 100.00  val/minp 85.26
epoch 40/40  lr 3.0e-06  train/loss 1.13  train/classification_loss 1.11  train/embedding_loss 0.02  val/map 96.81  val/rank1 98.00  val/rank5 100.00  val/rank10 100.00  val/minp 85.32
best epoch 39  val/map 96.96, saved in best/
```

The same rows come back from `train`. To plot them, from the returned list or later from a run's `metrics.csv`, use `plot_training_history`:

```python
from reid import plot_training_history

fig = plot_training_history(history)
fig = plot_training_history("runs/my_run")
```

![Training curves of OSNet x1.0 fine-tuned on Market-1501](../assets/training/market1501-training-history.png)

For the first 3 epochs the backbone is frozen except its final embedding layer, so validation mAP only climbs slowly, from 76.5 to 82.1. When the whole backbone unfreezes at epoch 4, mAP jumps to 92.6. Rank-1 starts at 98 and stays near 100, so on this small validation set of 100 people mAP is the score that shows progress. The learning rate drops to a tenth at epochs 31 and 36, and mAP keeps climbing slowly to its best, 96.96 at epoch 39, the epoch saved to `best/`.

The model itself ends on the last epoch, so load `best/` to use the best one. Its validation score is the best of many tries on the same crops, so it overstates the picked epoch. Report the score on the test set, which neither training nor validation sees.

## Watch the embeddings separate

To see how training is going beyond the losses, look at a projection of the embeddings and check that the embeddings of each identity get closer together and form a cluster. With `val_data` and `output_dir`, `train` plots the embeddings of the `plot_identities` validation identities with the most crops, projected onto 2 dimensions with PCA, before training and after every epoch. The plots are saved in `embeddings/` in `output_dir`, and in a notebook each shows under its epoch's line.

![Embeddings of 10 Market-1501 validation people before training and at epochs 2, 4 and 40](../assets/training/market1501-embeddings.webp)

Before training, the pretrained model already keeps a few people apart, such as 105 and 1408, while others overlap. At epoch 4, right after the backbone unfreezes, almost every person forms a tight cluster of their own. By epoch 40 several clusters overlap again in these two dimensions, even though validation mAP is higher than at epoch 4, because a two-dimensional projection shows only part of the embedding. So read the plots to check that people separate, and judge the model by its validation scores.

PCA is fitted again for every plot, so compare how tight each color is and how far it sits from the others, not where it lands.

## The run folder

The run folder holds everything a run produces:

| Path                   | Contents                                                                                                               |
| :--------------------- | :--------------------------------------------------------------------------------------------------------------------- |
| `last/`                | The model after the last epoch                                                                                         |
| `best/`                | The epoch with the highest `checkpoint_metric` on `val_data`                                                           |
| `metrics.csv`          | One row per epoch, after a row with the scores before training when there is `val_data`. The same rows `train` returns |
| `training_config.json` | The run's settings, including the validation protocol and the metric that picked `best/`                               |
| `embeddings/`          | With `val_data`, one embeddings plot from before training and one per epoch, unless `plot_identities=0`                |

Both `last/` and `best/` load with `ReIDModel.from_pretrained`. For a run on a model built from your own module, such as one made with `timm.create_model`, pass that module again as `architecture`, as [Train a model for tracking](training-for-tracking.md#train-and-validate-the-model) does. So that a new run never overwrites an old one, `train` refuses an `output_dir` that already holds a run.

## Results

We scored `osnet_x1_0_msmt17_combineall`, a model pretrained on MSMT17, on Market-1501 as published and after fine-tuning it on the Market-1501 training split. Fine-tuning used `train`'s defaults, held out 100 of the 751 training people for validation, and kept the epoch with the highest validation mAP. Both were scored once on the official Market-1501 test split with `RetrievalProtocol` and cosine distance.

| Model                          | Pretrained on | Fine-tuned on |  Rank-1  |   mAP    |
| :----------------------------- | :------------ | :------------ | :------: | :------: |
| `osnet_x1_0_msmt17_combineall` | MSMT17        | none          |   66.5   |   40.0   |
| `osnet_x1_0_msmt17_combineall` | MSMT17        | Market-1501   | **93.9** | **85.0** |

The fine-tuned model performs much better on Market-1501 than the pretrained one, raising Rank-1 from 66.5 to 93.9 and mAP from 40.0 to 85.0.

??? info "Training and evaluation code"

    ```python
    from reid import ReIDModel, RetrievalProtocol, load_market1501_test, load_market1501_train

    market_train = load_market1501_train("/path/to/Market-1501")
    train_crops, val_crops = market_train.train_val_split(num_val_identities=100, seed=42)
    query, gallery = load_market1501_test("/path/to/Market-1501")

    model = ReIDModel.from_pretrained("osnet_x1_0_msmt17_combineall")
    model.train(train_crops, output_dir="runs/market1501", val_data=val_crops)

    best_model = ReIDModel.from_pretrained("runs/market1501/best")
    result = best_model.evaluate(query, gallery, protocol=RetrievalProtocol())
    ```

The fine-tuned model is one training run. Its best epoch, 39 of 40, scored within 0.1 of the last epoch on test.
