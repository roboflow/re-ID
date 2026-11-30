---
title: Train a Re-ID model for tracking
description: Fine-tune a Re-ID model on crops cut from tracking video, with the classification loss kept inside each sequence, and validate it the way a tracker uses it.
---

# Train a model for tracking

Trackers can use a Re-ID model to re-identify objects that were occluded or left the frame, so they keep their ID. To do it accurately, the model has to be trained for your domain, on crops from your own footage.

Training a Re-ID model for tracking needs special attention in two places:

- **Turning the tracking dataset into crops.** A tracking dataset has a box for every object in every frame, so it gives far more crops than a Re-ID dataset, and neighboring frames repeat nearly the same image. An epoch over all of them is long, and most of it adds little.
- **Keeping training inside each sequence.** In single-camera tracking, track IDs only hold inside their own sequence, and the objects a tracker confuses are the ones that share a scene. So the classification loss should compare each object only with the others of its own sequence.

Everything else, from the pretrained model to the hyperparameters and the run folder, works as in [Train a model](training.md).

**What you'll learn:**

- How to convert tracking data into a Re-ID dataset
- How to set the length of an epoch for tracking crops
- How to keep the classification loss inside each sequence
- How to validate your model the way a tracker uses it

---

## Install

```bash
pip install reid
```

---

## Quickstart

Cut the crops from videos with ground-truth tracks, then train with fixed-length epochs, the classification loss computed per sequence and re-association validation.

```python
import timm

from reid import ReassociationProtocol, ReIDModel, load_identity_folders
from reid.data.mot import generate_mot_patches

generate_mot_patches(mot_root="/path/to/sportsmot/train", output_dir="/path/to/train", split="full")
generate_mot_patches(mot_root="/path/to/sportsmot/val", output_dir="/path/to/val", split="full")
train_crops = load_identity_folders("/path/to/train")
val_crops = load_identity_folders("/path/to/val")

model = ReIDModel(timm.create_model("convnext_tiny", pretrained=True, num_classes=0))
history = model.train(
    train_crops,
    output_dir="runs/sportsmot",
    val_data=val_crops,
    val_protocol=ReassociationProtocol(),
    epochs=20,
    steps_per_epoch=1000,
    lr=3e-5,
    classification_loss_per_sequence=True,
)
```

This starts from ConvNeXt-tiny with ImageNet weights from [timm](https://huggingface.co/docs/timm), the model behind the [Results](#results).

To run these steps end to end on SportsMOT and track a clip with the trained model, open the [tracking training tutorial](https://colab.research.google.com/github/roboflow/re-ID/blob/main/docs/cookbooks/how-to-train-reid-model-for-tracking.ipynb) in Colab.

## Convert tracking data into a Re-ID dataset

To turn a tracking dataset in the [MOT format](https://trackers.roboflow.com/develop/evaluations/download/#output) into a Re-ID dataset, use `generate_mot_patches`. It crops every box into one folder per track, named `<sequence>_<track_id>`, with one crop per frame. `load_identity_folders` then reads the folders back with one identity per track.

```python
from reid import load_identity_folders
from reid.data.mot import generate_mot_patches

generate_mot_patches(mot_root="/path/to/sportsmot/train", output_dir="/path/to/train", split="full")
train_crops = load_identity_folders("/path/to/train")
```

By default, `generate_mot_patches` keeps only the first half of each sequence, frames 1 to L // 2 + 1 of a sequence of L frames, so you can validate on the other half with `split="val_half"` when you have no other sequences. When your validation set has sequences of its own, as SportsMOT's does, pass `split="full"` to crop every frame.

We suggest keeping all the clips of one video in the same split. Clips of one video show the same people, often under different track IDs, so a model validated on a clip of a training video is scored on people it already learned, and the score says little about new footage.

## Set the epoch length

An epoch draws about as many crops as the set holds. On tracking crops that makes epochs long for little gain, since every object is cropped in every frame and neighboring crops of a track are nearly the same image. SportsMOT train alone holds 312,579 crops. `steps_per_epoch` sets an epoch to a fixed number of batches instead:

```python
history = model.train(train_crops, val_data=val_crops, epochs=20, steps_per_epoch=1000)
```

<!-- Source: 312,579 crops counted by the #34 notebook's crop cell and again by the study's control 6. Time: ConvNeXt-tiny with our recipe, sls-c-s42, 4,008 s on a Colab T4 (arm.json "seconds", validation on all of SportsMOT val included). 20 x 1000 x 32 = 640,000 draws. Full passes: 312,579 / 32 = 9,768 batches at 4,008 / 20,000 = 0.20 s each is about 33 minutes per pass, 10.9 hours for 20. -->

Each epoch then draws 1000 batches of 32 crops, 32,000 crops in all, and the model is validated after each one. 20 such epochs see about twice as many crops as SportsMOT train holds and took about an hour on a Colab T4. 20 epochs that each pass over all 312,579 crops would take about 11 hours, and would validate the model only once every half hour.

## Keep training inside each sequence

`train` learns from two loss functions at the same time. Both teach the model to tell identities apart, but in different ways:

- **The classification loss treats training as a classification problem.** A layer added on top of the model guesses which training identity each crop shows, out of all of them, and the model learns features that make the guess right. The layer is only used during training.
- **The triplet loss works directly on the embeddings**, the space where a tracker compares objects. In each batch it pulls the crops of the same identity closer together and pushes the crops of other identities at least a margin farther away.

The model's learning is directly tied to what it sees during training. The triplet loss compares a crop with the other identities in its batch, and the classification loss with every identity in the training set. On tracking crops, this can cause two problems.

**One person can become two identities.** A track ID only holds inside its sequence, so `generate_mot_patches` makes each track of each sequence its own identity, named `<sequence>_<track_id>`. SportsMOT cuts several clips from the same game, so a player seen in two clips becomes two identities, and the classification loss pushes the player away from themself.

**Most of the identities it compares are easy to tell apart.** A tracker has to tell apart the objects in one scene, such as teammates in the same uniform under the same light and camera. Against every identity in the set, a crop is mostly separated from players of other games, who differ in their uniform or the court.

To keep the classification loss inside each sequence, turn on `classification_loss_per_sequence`. It compares each crop only with the identities of its own sequence, which are known to be different people and are the ones a tracker could confuse it with:

```python
history = model.train(train_crops, val_data=val_crops, classification_loss_per_sequence=True)
```

The triplet loss doesn't change, and still compares each crop with the other identities in its batch, drawn from the whole set. A sequence with a single identity has no one to compare its crops with, so they get no classification loss, and `train` warns about it. [Results](#results) shows how much it helps as the gap between frames grows, and in a tracker.

<!-- Source: Rank-1 at the best/ epoch, seed 42 for every row. ConvNeXt-tiny: reid-release/numbers/loss_weights_sportsmot/outputs/C046_convnext_best.txt (sls-*-s42). FastReID SBS: outputs/C047_fastreid_best.txt (sls-sbs-*-s42); batches from one sequence seed 42 (sls-sbs-b-s42, finished 2026-11-30, best epoch 19, T4, snapshot 192d6ef9) is in outputs/C047_fastreid_best_2026-11-30.txt, same script. OSNet x1.0: outputs/C044_guide_arms.txt (g37_*, seed 42; trained from an earlier commit of the branch, pr37-16fa136dc28ff937, before the frozen snapshot, default and both on an L4, the other two on a T4; ConvNeXt-tiny and FastReID SBS all ran on a T4 from snapshot 192d6ef9). BatchNorm check: outputs/C045_bn_check.txt (card C045). -->

??? question "What about batches from one sequence?"

    Our first idea was to fix both problems in the batches. With `sample_per_sequence=True`, every batch comes from one sequence, so the triplet loss compares each crop only with the objects of its own scene:

    ```python
    history = model.train(train_crops, val_data=val_crops, sample_per_sequence=True)
    ```

    Those are the crops a tracker really has to tell apart, and the hardest ones, so we expected the model to learn to tell identities apart inside a sequence better. That didn't happen as we hoped. On ConvNeXt-tiny it did a bit better than batches from the whole set, mostly at long gaps, but computing the classification loss per sequence did better still, and turning on both was worse than the loss alone at short gaps and no better at long ones. On the two models with BatchNorm it was worse than the default at every gap.

    The tables below show the numbers for three models fine-tuned on SportsMOT train each way, as Rank-1 (%) on SportsMOT validation by frame gap, with the best of each column in bold:

    === "ConvNeXt-tiny (LayerNorm)"

        | Rank-1 (%) by frame gap          |    30    |    90    |   150    |   300    |
        | :------------------------------- | :------: | :------: | :------: | :------: |
        | Default                          |   84.2   |   71.7   |   68.5   |   63.4   |
        | Batches from one sequence        | **84.5** |   74.6   |   70.7   |   66.9   |
        | Classification loss per sequence |   84.4   | **76.8** | **74.1** |   69.9   |
        | Both                             |   83.0   |   75.3   |   74.0   | **70.5** |

        Training ConvNeXt-tiny from its ImageNet checkpoint in timm, at a learning rate of 3e-5.

    === "OSNet x1.0 (BatchNorm)"

        | Rank-1 (%) by frame gap          |    30    |    90    |   150    |   300    |
        | :------------------------------- | :------: | :------: | :------: | :------: |
        | Default                          | **83.9** |   71.5   |   68.9   |   63.2   |
        | Batches from one sequence        |   79.8   |   67.9   |   63.9   |   57.2   |
        | Classification loss per sequence |   82.2   | **75.0** | **72.1** | **67.8** |
        | Both                             |   76.7   |   67.4   |   66.2   |   62.0   |

        Training OSNet x1.0 from the `osnet_x1_0_msmt17_combineall` checkpoint.

    === "FastReID SBS (BatchNorm)"

        | Rank-1 (%) by frame gap          |    30    |    90    |   150    |   300    |
        | :------------------------------- | :------: | :------: | :------: | :------: |
        | Default                          | **84.4** |   70.5   |   66.5   |   61.6   |
        | Batches from one sequence        |   81.2   |   68.9   |   64.8   |   59.2   |
        | Classification loss per sequence |   83.8   | **74.7** | **71.8** | **68.0** |
        | Both                             |   79.6   |   67.8   |   65.7   |   61.0   |

        Training FastReID SBS from the `fastreid_mot17_sbs50` checkpoint.

    Each row is one training run with seed 42, the default of `train`.

    The reason is that batches only change what the triplet loss compares. The classification loss compares each crop with all 639 identities of SportsMOT train at every step, whatever the batch holds, so it keeps both problems unless it is computed per sequence. That is why our recipe uses the classification loss per sequence and leaves batches from one sequence out. Batches from one sequence may still help on data where every sequence looks very different from the others, since there a mixed batch is too easy to teach the model much, but we haven't tested that.

    The evidence points to BatchNorm for why they hurt. A batch from one sequence lets the network normalize with that sequence's own statistics, while at tracking time BatchNorm uses statistics averaged over all of training. Recomputing BatchNorm's statistics on each validation clip lifts the OSNet model trained on batches from one sequence from 79.8 to 83.9 at 30 frames, level with the default, which fits that explanation. The models differ in more than their normalization, so this is a possible explanation, though not confirmed.

This guide covers tracking with one camera, where each sequence numbers its own tracks. In multi-camera tracking, one ID follows a person across cameras. `generate_mot_patches` names each identity after its sequence, so it would split that person into one identity per camera. To train for it, you would have to build your Re-ID dataset taking care that each person has one identity across every camera.

## Train and validate the model

To validate a model for tracking, we need to score it the way a tracker uses it. A tracker links an object to one of the boxes in the frames that follow. So `ReassociationProtocol` takes a box and ranks the boxes of the same sequence a fixed gap later, 30 frames by default, by how close their embeddings are. `rank1` is the percentage of boxes whose closest match is the right one. For `mrr`, each box scores 1/r, where r is the rank of the right match, averaged over the boxes. Pass it as `val_protocol`, and `train` keeps the epoch with the highest MRR in `best/`:

```python
from reid import ReassociationProtocol

history = model.train(train_crops, val_data=val_crops, val_protocol=ReassociationProtocol())
```

MRR also gives credit when the right match comes a close second, so it keeps moving as training improves the ranking, while Rank-1 only changes when a match reaches first place. `train` prints and plots both. To keep the epoch with the best Rank-1 instead, pass `checkpoint_metric="rank1"`.

While it trains, `train` prints the scores before training, then one line per epoch with its learning rate, losses and validation scores, and ends with the epoch it saved to `best/`. For example, this training call:

```python
model = ReIDModel(timm.create_model("convnext_tiny", pretrained=True, num_classes=0))
history = model.train(
    train_crops,
    output_dir="runs/sportsmot",
    val_data=val_crops,
    val_protocol=ReassociationProtocol(),
    epochs=20,
    steps_per_epoch=1000,
    lr=3e-5,
    classification_loss_per_sequence=True,
)
```

prints:

<!-- Source: reid-release/numbers/loss_weights_sportsmot/executed/sls-c-s42/sls-c-s42.ipynb, the run behind the tracking results (card C046, seed 42, Colab T4), printed lines verbatim. -->

```text
before training  val/rank1 39.78  val/mrr 56.55
epoch 1/20  lr 6.0e-06  train/loss 3.19  train/classification_loss 2.74  train/embedding_loss 0.45  val/rank1 39.78  val/mrr 56.55
epoch 2/20  lr 1.2e-05  train/loss 3.05  train/classification_loss 2.61  train/embedding_loss 0.45  val/rank1 39.78  val/mrr 56.55
epoch 3/20  lr 1.8e-05  train/loss 2.90  train/classification_loss 2.45  train/embedding_loss 0.45  val/rank1 39.78  val/mrr 56.55
epoch 4/20  lr 2.4e-05  train/loss 1.82  train/classification_loss 1.66  train/embedding_loss 0.17  val/rank1 78.98  val/mrr 87.23
...
epoch 10/20  lr 3.0e-05  train/loss 0.68  train/classification_loss 0.65  train/embedding_loss 0.04  val/rank1 84.38  val/mrr 90.70
...
epoch 19/20  lr 3.0e-07  train/loss 0.60  train/classification_loss 0.58  train/embedding_loss 0.02  val/rank1 83.93  val/mrr 90.42
epoch 20/20  lr 3.0e-07  train/loss 0.59  train/classification_loss 0.58  train/embedding_loss 0.02  val/rank1 83.65  val/mrr 90.26
best epoch 10  val/mrr 90.70, saved in best/
```

To plot them, use `plot_training_history`:

```python
from reid import plot_training_history

fig = plot_training_history("runs/sportsmot")
```

![Training curves of ConvNeXt-tiny fine-tuned on SportsMOT with the classification loss per sequence](../assets/training/sportsmot-convnext-training-history.png)

At the beginning, the validation curves start flat because the backbone stays frozen for the first 3 epochs, as `freeze_backbone_epochs` sets, and only the new classification layer learns. The backbone is what produces the embeddings, so validation stays at its starting values until it unfreezes at epoch 4, when Rank-1 jumps to 79.0 and MRR to 87.2. The learning rate warms up over the first 5 epochs, holds at 3e-5, and drops to a tenth at epochs 16 and 18, as the bottom panel shows. Validation peaks at epoch 10 with an MRR of 90.70 and stays within 1.4 of it afterwards, so `train` keeps epoch 10 in `best/`.

With `val_data` and `output_dir`, `train` also plots the validation embeddings after every epoch, as in [Watch the embeddings separate](training.md#watch-the-embeddings-separate).

## Results

This section shows the results of the choices explained above, to find out what works best for training a Re-ID model for tracking. We fine-tuned each model on SportsMOT train with the classification loss per sequence and with the classification loss over all identities, and compared them first on re-association as the gap between frames grows, then in a tracker.

### Re-association

How often the right player ranks first on SportsMOT val as the gap between frames grows.

<!-- Source: Rank-1 at the best/ epoch, seed 42, scored with ReassociationProtocol on SportsMOT val. ConvNeXt-tiny: reid-release/numbers/loss_weights_sportsmot/outputs/C046_convnext_best.txt (sls-a-s42, sls-c-s42, the tracked models; card C046, verified). OSNet x1.0: outputs/C044_guide_arms.txt (g37_default, g37_clps; card C044). FastReID SBS: outputs/C047_fastreid_best.txt (sls-sbs-a-s42, sls-sbs-c-s42; card C047). All trained from the classification_loss_per_sequence branch. Every row uses the same queries, 4,238 at 30 frames down to 1,914 at 300. -->

=== "ConvNeXt-tiny"

    | Rank-1 (%) by frame gap                       |    30    |    90    |   150    |   300    |
    | :-------------------------------------------- | :------: | :------: | :------: | :------: |
    | Classification loss over all identities       |   84.2   |   71.7   |   68.5   |   63.4   |
    | Classification loss per sequence (our recipe) | **84.4** | **76.8** | **74.1** | **69.9** |

    Training ConvNeXt-tiny from its ImageNet checkpoint in timm, at a learning rate of 3e-5.

=== "OSNet x1.0"

    | Rank-1 (%) by frame gap                       |    30    |    90    |   150    |   300    |
    | :-------------------------------------------- | :------: | :------: | :------: | :------: |
    | Classification loss over all identities       | **83.9** |   71.5   |   68.9   |   63.2   |
    | Classification loss per sequence (our recipe) |   82.2   | **75.0** | **72.1** | **67.8** |

    Training OSNet x1.0 from the `osnet_x1_0_msmt17_combineall` checkpoint.

=== "FastReID SBS"

    | Rank-1 (%) by frame gap                       |    30    |    90    |   150    |   300    |
    | :-------------------------------------------- | :------: | :------: | :------: | :------: |
    | Classification loss over all identities       | **84.4** |   70.5   |   66.5   |   61.6   |
    | Classification loss per sequence (our recipe) |   83.8   | **74.7** | **71.8** | **68.0** |

    Training FastReID SBS from the `fastreid_mot17_sbs50` checkpoint.

<!-- Source: the gaps are differences of the seed-42 tables above. At 300 frames: ConvNeXt-tiny 69.9 - 63.4 = 6.5, FastReID SBS 68.0 - 61.6 = 6.4, OSNet 67.8 - 63.2 = 4.6. At 30 frames: OSNet 83.9 - 82.2 = 1.7. OSNet from 90 frames: 3.5, 3.2 and 4.6. DanceTrack: card C048, ConvNeXt-tiny seeds 42 and 1, no gap's interval excludes zero (REPORT_2026-11-27.md, "Conclusions, 2026-11-29"). -->

On all three models, the classification loss per sequence helps more at longer gaps, and at 300 frames it ranks the right player first 4.6 to 6.5 points more often. At 30 frames the two losses are close on ConvNeXt-tiny and FastReID SBS. OSNet gives up 1.7 points there, but gains 3.2 to 4.6 from 90 frames on. On DanceTrack, where no person appears in two videos, it made no measurable difference at any gap, so it pays off when the same people appear in several sequences.

### Tracking

BoT-SORT on the SportsMOT test split, without Re-ID and with ConvNeXt-tiny trained both ways, using the same detections and motion parameters. We tuned each model's Re-ID settings on val with the [trackers tuner](https://trackers.roboflow.com/develop/guides/tune/), then tracked the test split once.

<!-- Source: Codabench SportsMOT test, 2026-11-30, submissions 1075583 (default) and 1075582 (per-sequence loss): reid-release/numbers/sportsmot_test_cnx{default,clps}_bot_t0.1979_g1.0_b580_codabench.json. Encoders are card C046's seed-42 runs (tracking_encoders/sls_{a,c}_s42/best). Tuning: reid-release/numbers/tune/sportsmot_cnx_{default,clps}{,_buffer,_gateoff}. The none row is the SportsMOT none row of the trackers ReID guide's Results (docs/guides/reid.md), tuned BoT-SORT without Re-ID, Codabench submission 926561: HOTA 74.146, IDF1 74.057, MOTA 96.887 (reid-release/numbers/sportsmot_test_submissions_2026-09-14.md). The trackers tracker comparison's tuned BoT-SORT row prints IDF1 74.0; that row predates submission 926561 (it was there by 2026-08-11, trackers v2.6.0) and its raw score isn't in reid-release, so it may be another run. The gains are from raw scores: HOTA 83.730 - 74.146 = 9.584, IDF1 89.415 - 74.057 = 15.358, and per-sequence minus default 1.896 HOTA, 3.115 IDF1, 0.298 MOTA. Write-up: REPORT_2026-11-27.md, "Tracking, 2026-11-30". Val HOTA: 84.34 (default) and 84.64 (per-sequence loss) with thresholds tuned at buffer 30, 88.78 and 89.70 at proximity 1.0 and buffer 580 (same report). -->

| Re-ID model                                                  |   HOTA   |   IDF1   |   MOTA   |
| :----------------------------------------------------------- | :------: | :------: | :------: |
| none                                                         |   74.1   |   74.1   | **96.9** |
| Our recipe, with the classification loss over all identities |   81.8   |   86.3   | **96.9** |
| Our recipe                                                   | **83.7** | **89.4** |   96.6   |

Re-ID trained with our recipe adds 9.6 HOTA and 15.4 IDF1 to BoT-SORT. The classification loss per sequence accounts for 1.9 HOTA and 3.1 IDF1 of that, for 0.3 MOTA.

Most of what Re-ID adds here comes from two tracker settings. BoT-SORT only consults appearance for a track and a detection whose boxes overlap enough, as `proximity_threshold` sets. While a player is lost, their predicted box keeps moving, so after a long gap it barely overlaps where they reappear. Any threshold below 1.0 then blocks the match. At exactly 1.0 the overlap check is off, and a lost player can come back on appearance alone. A long `lost_track_buffer` keeps the lost track waiting for them longer before it is dropped. Together, the two took val HOTA from about 84 to 89 and 90. A tuner that searches `proximity_threshold` over a continuous range almost never lands on exactly 1.0, so try 1.0 on its own.

??? info "Training and tracking configuration"

    Both models were trained with the settings below, with the other arguments of `train` at their defaults, and differ only in `classification_loss_per_sequence`. All runs use the same YOLOX detections and the BoT-SORT motion parameters from the [tracker comparison](https://trackers.roboflow.com/develop/evaluations/results/).

    ```yaml
    Training:
      model: timm convnext_tiny, ImageNet weights
      train_data: SportsMOT train, generate_mot_patches(split="full")
      val_data: SportsMOT val, generate_mot_patches(split="full")
      val_protocol: ReassociationProtocol()
      epochs: 20
      steps_per_epoch: 1000
      lr: 3.0e-5
      seed: 42

    Our recipe, with the classification loss over all identities:
      classification_loss_per_sequence: false
      best epoch: 12

    Our recipe:
      classification_loss_per_sequence: true
      best epoch: 10

    Tracking, both models:
      reid_config.appearance_threshold: 0.1979
      reid_config.proximity_threshold: 1.0
      lost_track_buffer: 580
    ```

---

## Takeaway

Cut the crops with `generate_mot_patches`, keep epochs short with `steps_per_epoch`, and when the same people appear in several sequences, train with `classification_loss_per_sequence=True`. Validate with `ReassociationProtocol` so `best/` holds the epoch that re-associates best. In BoT-SORT, try `proximity_threshold=1.0` with a long `lost_track_buffer`, so lost players can come back on appearance alone.
