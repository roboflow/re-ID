---
title: Re-ID documentation
description: Tools to extract and evaluate re-identification embeddings.
---

# Re-ID

Re-ID provides tools to load, train, and evaluate re-identification models. Extract appearance embeddings from cropped images or detection boxes, and compare model performance with retrieval and re-association protocols.

Person re-identification (Re-ID) recognizes the same person in different images: in another camera, or later in a video after they were out of view. A Re-ID model turns each crop of a person into an embedding, a vector of numbers. Crops of the same person get embeddings that are close together and crops of different people get embeddings far apart, so the distance between two embeddings tells how likely the two crops show the same person.

<video width="100%" style="aspect-ratio: 16/9;" controls muted loop preload="none" poster="assets/reid-gallery-retrieval-poster.webp" aria-label="Gallery retrieval with osnet_x1_0_msmt17_combineall">
  <source src="assets/reid-gallery-retrieval.mp4" type="video/mp4">
</video>

<p align="center" style="margin-top: -0.4em;"><small>Gallery retrieval with <code>osnet_x1_0_msmt17_combineall</code>: crops ranked by cosine distance to a query player, closest first.</small></p>

---

## Install

```bash
pip install -U reid
```

## Quickstart

```python
import numpy as np
import supervision as sv
from reid import ReIDModel

model = ReIDModel.from_pretrained("osnet_x1_0_msmt17_combineall")
frame = np.zeros((256, 128, 3), dtype=np.uint8)
detections = sv.Detections(xyxy=np.array([[0, 0, 128, 256]], dtype=np.float32))
embeddings = model.extract_embeddings(detections, frame)

print(embeddings.shape)  # (1, 512)
```

## Guides

- [Load a model](guides/loading.md): use pretrained weights or load a saved model
- [Evaluate a model](guides/evaluation.md): how a query is ranked against a gallery, and how to measure a model's accuracy
- [Train a model](guides/training.md): fine-tune a model on crops of your own objects and keep its best epoch
- [Train a model for tracking](guides/training-for-tracking.md): train on crops cut from tracking video and validate the way a tracker uses the model
- [Re-ID metrics](learn/metrics.md): understand Rank-k, mAP, mINP, and MRR

## Tutorials

<div class="grid cards" markdown>

- **How to Use Re-ID**

    ---

    <a href="https://colab.research.google.com/github/roboflow/re-ID/blob/main/docs/cookbooks/how-to-use-reid.ipynb"><img src="assets/tutorials/rank-metrics.jpg" alt="A query player and the first eight crops of the gallery ranked by distance, the same player at ranks 1 to 6" width="1280" height="720" loading="lazy" decoding="async"></a>

    Load a model, match the boxes of a MOT17 frame to a later frame with `distance_matrix`, see identities cluster, and evaluate with retrieval and re-association.

    [:simple-googlecolab: Run Google Colab](https://colab.research.google.com/github/roboflow/re-ID/blob/main/docs/cookbooks/how-to-use-reid.ipynb)

- **How to Benchmark Re-ID Models**

    ---

    <a href="https://colab.research.google.com/github/roboflow/re-ID/blob/main/docs/cookbooks/how-to-benchmark-reid-models.ipynb"><img src="assets/query-gallery.webp" alt="A query player, a gallery of crops, and the gallery ranked by similarity with the matches outlined" width="1600" height="830" loading="lazy" decoding="async"></a>

    Evaluate OSNet x1.0 on Market-1501 and MSMT17 and compare against the torchreid model zoo.

    [:simple-googlecolab: Run Google Colab](https://colab.research.google.com/github/roboflow/re-ID/blob/main/docs/cookbooks/how-to-benchmark-reid-models.ipynb)

- **How to Train a Re-ID Model**

    ---

    <a href="https://colab.research.google.com/github/roboflow/re-ID/blob/main/docs/cookbooks/how-to-train-reid-model.ipynb"><img src="assets/tutorials/train-reid.jpg" alt="Market-1501 crops of five people framed in five colors, next to their embeddings mixed together and then separated by person" width="1280" height="720" loading="lazy" decoding="async"></a>

    Fine-tune a pretrained model on Market-1501, keep the best epoch, score it on the test split, and see how the trained model arranges people in its embedding space.

    [:simple-googlecolab: Run Google Colab](https://colab.research.google.com/github/roboflow/re-ID/blob/main/docs/cookbooks/how-to-train-reid-model.ipynb)

- **How to Train a Re-ID Model for Tracking**

    ---

    <a href="https://colab.research.google.com/github/roboflow/re-ID/blob/main/docs/cookbooks/how-to-train-reid-model-for-tracking.ipynb"><img src="assets/tutorials/train-reid-tracking.jpg" alt="Basketball players tracked in five colors, next to their embeddings mixed together and then separated by player" width="1280" height="720" loading="lazy" decoding="async"></a>

    Turn SportsMOT tracking data into Re-ID crops, fine-tune a model, score it the way a tracker uses it, and track a basketball clip with BoT-SORT.

    [:simple-googlecolab: Run Google Colab](https://colab.research.google.com/github/roboflow/re-ID/blob/main/docs/cookbooks/how-to-train-reid-model-for-tracking.ipynb)

</div>
