# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### 🚀 Added

- **Train a model.** `ReIDModel.train(train_data)` fine-tunes the model on a `ReIDSplit` with a classification and an embedding loss, and returns each epoch's losses. With `output_dir`, it saves the model and `metrics.csv` after every epoch. ([#32](https://github.com/roboflow/re-ID/pull/32))
- **Triplet loss.** `TripletLoss(margin=0.3)` is the default embedding loss of `ReIDModel.train`; pass your own with `embedding_loss`. ([#32](https://github.com/roboflow/re-ID/pull/32))
- **Embedding length.** `ReIDModel.embedding_dim` gives the length of the embeddings a model returns. ([#32](https://github.com/roboflow/re-ID/pull/32))
- **Quiet saves.** `ReIDModel.save(directory, verbose=False)` does not log the folder. ([#32](https://github.com/roboflow/re-ID/pull/32))
- **Benchmark train and validation loaders.** `load_market1501_train`, `load_msmt17_train` and `load_msmt17_val` each return one `ReIDSplit`; Market-1501 has no validation split of its own. ([#31](https://github.com/roboflow/re-ID/pull/31))
- **Split by person.** `ReIDSplit.train_val_split(num_val_identities, seed=0)` divides a split into training and validation splits that share no person. ([#31](https://github.com/roboflow/re-ID/pull/31))
- **Explicit re-association gallery.** `ReIDModel.evaluate(data, gallery, protocol=ReassociationProtocol())` takes queries from `data` and their candidates from `gallery`. ([#31](https://github.com/roboflow/re-ID/pull/31))

### 🌱 Changed

- **Re-association skips are reported.** MOT re-association results report how many crops `query_stride` left out, under the metadata key `num_off_stride_crops`. ([#31](https://github.com/roboflow/re-ID/pull/31))
- **Junk gallery images are not candidates.** Re-association skips junk gallery images when it builds candidates. Data in which every image has the default junk ID `-1` now raises an error; if `-1` is a real person in your data, build the `ReIDSplit` with `gallery_junk_pids=frozenset()`. ([#31](https://github.com/roboflow/re-ID/pull/31))
- **Clearer loader errors.** The Market-1501 and MSMT17 loaders raise a clear error when a folder or list holds no images, or an MSMT17 list entry is malformed. An empty folder or list used to load as an empty split; check the dataset path if you now see this error. ([#31](https://github.com/roboflow/re-ID/pull/31))
- **New runtime dependency:** `pydeprecate>=0.9.0`. ([#31](https://github.com/roboflow/re-ID/pull/31))
- **New runtime dependency:** `tqdm>=4.42.1`. ([#32](https://github.com/roboflow/re-ID/pull/32))
- **Newer PyTorch required.** `reid` now needs `torch>=2.3` and `torchvision>=0.18`, up from 2.0 and 0.15. ([#32](https://github.com/roboflow/re-ID/pull/32))
- **Clearer error for an unknown architecture.** Loading a saved folder whose `reid_config.json` names an unregistered architecture now says that the name may be your own module's class, and lists the registered names. ([#32](https://github.com/roboflow/re-ID/pull/32))

### 🔧 Fixed

- **Saved custom modules reload.** `from_pretrained(folder, architecture=module)` now loads a folder saved from your own `nn.Module` when its layers have names such as `model`, `encoder` or `classifier`, and when it has no weights at all. ([#32](https://github.com/roboflow/re-ID/pull/32))
- **`save` handles shared weights.** `ReIDModel.save` no longer fails on a module whose layers share one weight tensor, or whose weights are not contiguous in memory. ([#32](https://github.com/roboflow/re-ID/pull/32))

### 🗑️ Deprecated

- **Test loaders renamed.** Use `load_market1501_test` instead of `load_market1501`, and `load_msmt17_test` instead of `load_msmt17`. The old names are deprecated in 0.2.0 and will be removed in 0.5.0. ([#31](https://github.com/roboflow/re-ID/pull/31))

## [0.1.0] — 2026-10-30

First public release of `reid`: appearance embeddings and Re-ID evaluation for tracking, on top of `supervision`.

### 🚀 Added

- **Load trained Re-ID models from anywhere.** `ReIDModel.from_pretrained(source, *, architecture=None, preprocessing=None, device="auto")` takes a curated alias, an `hf://` repo or file, a `gd://` link, an `http(s)://` file or folder URL, a local weights file, or a directory written by `ReIDModel.save`. Weights must match the architecture: all of it for a curated or saved model unless its architecture is overridden, at least half for a bare weights file or an architecture override. URL downloads are cached, and pickle loading is refused for `http(s)://` weights. ([#1](https://github.com/roboflow/re-ID/pull/1), [#7](https://github.com/roboflow/re-ID/pull/7), [#12](https://github.com/roboflow/re-ID/pull/12), [#22](https://github.com/roboflow/re-ID/pull/22), [#25](https://github.com/roboflow/re-ID/pull/25))
- **Build, move and save models.** `ReIDModel(architecture, *, preprocessing=None, device="auto")` builds an architecture by name or `timm:<name>` with random weights, or wraps your own `nn.Module`; `ReIDModel.save(directory)` writes `weights.safetensors` plus `reid_config.json` and round-trips through `from_pretrained`; `to(device)` moves it between devices, and the read-only `device` property reports its current device. ([#1](https://github.com/roboflow/re-ID/pull/1), [#7](https://github.com/roboflow/re-ID/pull/7), [#22](https://github.com/roboflow/re-ID/pull/22))
- **Embeddings for detections.** `ReIDModel.extract_embeddings(detections, frame)` embeds `supervision.Detections` crops from a BGR frame; `extract_embeddings_from_paths(paths, num_workers=...)` embeds crops on disk. ([#1](https://github.com/roboflow/re-ID/pull/1), [#7](https://github.com/roboflow/re-ID/pull/7))
- **Evaluation protocols.** `ReIDModel.evaluate(data, gallery=None, *, protocol=...)` returns a `ReIDResult`. `RetrievalProtocol` reports mAP, rank-1/5/10 and mINP; `ReassociationProtocol` reports rank-1 and MRR for re-finding an identity after `gap_frames`. Custom protocols subclass `EvaluationProtocol`. ([#1](https://github.com/roboflow/re-ID/pull/1), [#7](https://github.com/roboflow/re-ID/pull/7))
- **Public `distance_matrix`.** `distance_matrix(query, gallery, *, distance="cosine" | "euclidean")` exposes the distances `evaluate` ranks with, in float32; an empty side gives an empty matrix. ([#11](https://github.com/roboflow/re-ID/pull/11))
- **Datasets.** `ReIDSplit`, `load_market1501`, `load_msmt17` and `load_identity_folders` (one folder per identity). ([#1](https://github.com/roboflow/re-ID/pull/1), [#7](https://github.com/roboflow/re-ID/pull/7))
- **MOT crops for re-association.** `reid.data.mot.generate_mot_patches` turns MOT-format sequences into identity-folder crops, with `MOTSplit` (`train_half`, `val_half`, `full`) and MOT17 detector-variant dedup. ([#7](https://github.com/roboflow/re-ID/pull/7))
- **Model catalog.** `list_aliases()` with curated weights: `osnet_x1_0_msmt17_combineall`, `fastreid_mot17_sbs50` (`FASTREID_MOT17_SBS50`), and the Roboflow Trackers encoders `osnet_x1_0_mot17`, `osnet_x1_0_sportsmot`, `osnet_x1_0_dancetrack`, `osnet_x1_0_soccernet`. ([#1](https://github.com/roboflow/re-ID/pull/1), [#7](https://github.com/roboflow/re-ID/pull/7), [#12](https://github.com/roboflow/re-ID/pull/12))
- **Architectures.** OSNet x0.25/x0.5/x0.75/x1.0, FastReID SBS ResNeSt50 and any `timm:<name>` backbone; `list_architectures()`. ([#1](https://github.com/roboflow/re-ID/pull/1))
- **Preprocessing.** `ReIDPreprocessing` (input size, resize mode, `to_dict`/`from_dict`, stored in `reid_config.json`) and `Interpolation`, resizing with PIL to match torchreid. ([#1](https://github.com/roboflow/re-ID/pull/1), [#7](https://github.com/roboflow/re-ID/pull/7))
- **Typed package** (`py.typed`) for Python 3.10+, Apache-2.0. ([#1](https://github.com/roboflow/re-ID/pull/1), [#6](https://github.com/roboflow/re-ID/pull/6))
- **Documentation site** at reid.roboflow.com: loading and evaluation guides, metrics explained with a video and figures, API reference from docstrings, and tutorial notebooks. ([#4](https://github.com/roboflow/re-ID/pull/4), [#5](https://github.com/roboflow/re-ID/pull/5), [#8](https://github.com/roboflow/re-ID/pull/8), [#9](https://github.com/roboflow/re-ID/pull/9), [#13](https://github.com/roboflow/re-ID/pull/13), [#14](https://github.com/roboflow/re-ID/pull/14), [#16](https://github.com/roboflow/re-ID/pull/16))
