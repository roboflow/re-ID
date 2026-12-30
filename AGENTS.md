# Agent Guidelines for `reid`

Instructions for AI coding agents. [CONTRIBUTING.md](.github/CONTRIBUTING.md) holds the rules for everyone and wins where the two differ. Read it before you change code. This file adds the architecture, the invariants that are easy to break, and the mistakes agents tend to make.

## Before you code

- Read the task and the code around it. Check whether the feature already exists under another name.
- Plan first when a change touches several files or the public API.
- A new public name, model, dataset loader or runtime dependency needs an issue and a maintainer's agreement first. Say so instead of adding it unasked.
- Make the smallest change that solves the problem, and leave unrelated code alone.

## Commands

```bash
uv sync --all-extras --group docs           # install
uv run pytest -m "not slow"                 # tests, as in CI
uv run pre-commit run --all-files           # lint, format, license headers, spelling
uv run --group docs mkdocs build --strict   # docs, as in CI
```

Run the tests before you start, so you can tell a new failure from an old one. Run `ruff` and `mdformat` through pre-commit, which pins their versions. Commit `uv.lock` when dependencies change: CI installs with `--frozen`.

## Architecture

```
src/reid/
├── __init__.py        — public API; kept small on purpose
├── model.py           — ReIDModel: from_pretrained, extract_embeddings, evaluate, train, save
├── catalog.py         — pretrained names (ALIASES), ModelCard, reid_config.json
├── loaders.py         — downloads, weights cache, state-dict loading, load-plan resolution
├── preprocessing.py   — ReIDPreprocessing: resize, normalization, color order
├── crop_dataset.py    — torch Dataset over crop files
├── checks.py          — input checks shared by data and eval
├── architectures/     — OSNet, FastReID SBS and timm backbones; registry.py builds them by name
├── data/              — ReIDSplit, benchmark loaders, identity folders, MOT crops
├── eval/              — distance_matrix, metrics, evaluation protocols
└── training/          — the parts of ReIDModel.train: epoch, losses, sampler, schedule, augmentation, output files
```

`from_pretrained` works in three steps: `resolve_load_plan` turns the source into an architecture, weights and preprocessing; `resolve_weights` finds or downloads the file; `load_state_dict` copies matching tensors and enforces the required share.

## Invariants

- **Color order.** `extract_embeddings` takes a BGR frame and converts it. `extract_embeddings_from_paths` reads RGB with Pillow. A swapped channel order raises no error and only lowers accuracy.
- **Array types.** Tensors stay inside `ReIDModel`. Embeddings leave through `_embed_batch` as `float32` NumPy arrays of shape `(N, D)`, not normalized. `reid.eval` is NumPy only.
- **Preprocessing.** Resizing uses Pillow, to match torchreid. Do not replace it with OpenCV or tensor resizing: the pixels differ, and so do the scores.
- **Loading strictness.** A pretrained name or a saved model must match every weight tensor. A bare weights file, or an overridden architecture, must match at least half. Do not lower these limits to make a checkpoint load.
- **Untrusted weights.** Weights from `http(s)://` never load with `weights_only=False`. Do not add a new path that unpickles a remote file. Prefer `.safetensors`.
- **Saved models.** A folder with `weights.safetensors` and `reid_config.json` from an earlier release must keep loading.
- **Evaluation.** Query and gallery selection is deterministic. Junk identities are left out of the ranking. `RetrievalProtocol` also leaves out gallery images with the same identity and camera as the query; `ReassociationProtocol` keeps them. Metrics are percentages. A metric change needs a hand-checked example or a comparison with a reference implementation.
- **Downstream use.** [Roboflow Trackers](https://github.com/roboflow/trackers) calls `ReIDModel.from_pretrained(source=, architecture=, device=)` and `extract_embeddings(detections, frame)`. Keep these names, and the shape and dtype of the result.

## Common mistakes

- **Breaking the public API.** Stricter validation or a new return shape counts, not only a rename. See [Compatibility](.github/CONTRIBUTING.md#compatibility).
- **Tests that download.** Mock the download, or mark the test `slow`. Use random weights (`ReIDModel("osnet_x1_0", device="cpu")`) or a tiny `nn.Module` when the values do not matter.
- **Tests that cannot fail.** Do not assert a constant copied from the implementation, or only a shape when the values are the behavior. Uniform or square images hide flipped axes and swapped channels.
- **Copied tests.** Extend a parametrized test before you write a new one. See [Tests](.github/CONTRIBUTING.md#tests).
- **Invented APIs.** Check the installed version of `timm`, `torch` or `supervision` before you use a function.
- **Unmeasured numbers.** Never write an accuracy or speed figure that you did not measure or cannot cite. State the dataset, distance and hardware.
- **Platform assumptions.** CI runs on Linux, Windows and macOS. Use `pathlib`, pass `encoding="utf-8"`, and do not assume a GPU.
- **Stale text.** After a behavior change, search the docstrings, `README.md`, `docs/` and the notebooks for the old claim.

## Before you finish

1. Tests and pre-commit pass. For a bug fix, the new test fails without the fix.
2. New public names have a docstring with an example and an entry in `docs/api/`.
3. `CHANGELOG.md` has an entry if users can notice the change.
4. The report says what you ran and what you could not check.

Commit, push or open a pull request only when asked. Follow the [pull request template](.github/PULL_REQUEST_TEMPLATE.md).

To review a change, follow the [code-review skill](.github/skills/code-review/SKILL.md).

## GitHub Actions

- Pin actions to a full commit SHA, with the version in a comment.
- Give workflows read-only permissions and raise them per job. Set a timeout on every job.
- Pass event values such as branch names through environment variables, never straight into shell code.
- A `pull_request_target` job must never check out or run code from the pull request.

## Keep this file current

Update it in the same pull request when a change alters the architecture, an invariant or a command. Put rules that also apply to people in `CONTRIBUTING.md`, and link to them from here.
