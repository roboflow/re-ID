# Contributing to Re-ID

Thank you for helping to improve `reid`. Bug reports, documentation fixes, tests, new features and new model weights are all welcome.

Please follow our [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately, as described in the [security policy](SECURITY.md), never in a public issue.

> [!IMPORTANT]
>
> - **Sign the Contributor License Agreement (CLA).** The CLA assistant bot comments on your first pull request with a link. We can only merge pull requests from contributors who have signed.
> - **Contribute from a personal fork** and keep **Allow edits by maintainers** enabled. GitHub does not let maintainers push to a branch in an organization-owned fork, so we could not fix a small issue or rebase for you.

## What fits this project

`reid` loads re-identification models, turns crops into appearance embeddings, and measures how well those embeddings match identities. It is used inside trackers such as [Roboflow Trackers](https://github.com/roboflow/trackers), so the core install and the public API stay small.

Open an issue before you start on any of these, so we can agree on the approach first:

- a new public function, class or argument
- a new architecture, pretrained model or dataset loader
- a new runtime dependency
- a change to the behavior of an existing public name

Small fixes to code, tests or documentation can go straight to a pull request.

## Make a change

### 1. Fork and clone

Fork `roboflow/re-ID` into your personal account, then:

```bash
git clone https://github.com/YOUR_USERNAME/re-ID.git
cd re-ID
git remote add upstream https://github.com/roboflow/re-ID.git
git fetch upstream
```

### 2. Install

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/), then the project with its development and documentation dependencies, and check that the tests pass:

```bash
uv sync --all-extras --group docs
uv run pytest -m "not slow"
```

The package supports Python 3.10 and newer. The pre-commit hooks run on Python 3.12, so that version must be available too: `uv python install 3.12`.

### 3. Create a branch

Branch from `upstream/main`, with a prefix that describes the change:

```bash
git checkout -b fix/short-description upstream/main
```

| Prefix      | Use for                               |
| :---------- | :------------------------------------ |
| `feat/`     | New features                          |
| `fix/`      | Bug fixes                             |
| `docs/`     | Documentation                         |
| `test/`     | Tests only                            |
| `refactor/` | Code changes that keep behavior as is |
| `ci/`       | Workflows                             |
| `chore/`    | Maintenance and tooling               |

### 4. Change and check

Keep the change focused on one thing. Before you push, run the same checks as CI:

```bash
uv run pre-commit run --all-files
uv run pytest -m "not slow"
```

Pre-commit fixes many problems itself. When it changes files, review them, stage them and run it again. To run it on every commit, install the git hook once with `uv run pre-commit install`.

### 5. Commit and push

Stage the files you changed by name and write a [conventional commit](https://www.conventionalcommits.org/) message, `<type>: <description>`. The types are the branch prefixes above, plus `perf` and `build`:

```bash
git add src/reid/loaders.py tests/test_model.py # replace with the files you changed
git commit -m "fix: reject an empty weights file"
git push -u origin fix/short-description
```

### 6. Open a pull request

Open it against `main` and fill in the template. Then:

- Sign the CLA when the bot asks.
- Wait for CI. For a first contribution, a maintainer has to approve the workflow run.
- Answer review comments with new commits rather than a force-push, so reviewers can see what changed. Pull requests are squashed when merged.

CI runs the hooks, the tests on Linux, Windows and macOS with Python 3.10 to 3.13, a strict documentation build when `docs/` or `src/` changes, and a package build. The workflows in [`.github/workflows/`](workflows) are the source of truth.

## Code

### Style

- Ruff formats and lints the code, with lines of up to 120 characters.
- Type hints are required on every new function, tests included. The package ships `py.typed`, so its annotations are part of what users get. CI does not run a type checker yet.
- Every Python file starts with the license header. The `insert-license` hook adds it.
- Use names that say what a value holds. A formula symbol belongs in the docstring.
- Search for an existing helper before you write one.
- Do not leave a trailing comma after the last parameter when the signature fits on one line. The formatter reads that comma as a request for one parameter per line.
- Comments explain why the code is there, such as an invariant or the origin of a constant. They do not restate the code.
- Give a condition that spans several lines, or nests `and` and `or`, a one-line comment that says what it decides.

### Docstrings

New functions and classes need a [Google-style docstring](https://google.github.io/styleguide/pyguide.html#383-functions-and-methods). Public ones also need `Args`, `Returns` and `Raises` where they apply, and an example. Do not repeat types that are in the signature.

```python
def list_backbones(prefix: str = "") -> list[str]:
    """Return the names of the available backbones, sorted.

    Args:
        prefix: Only return names that start with this text.

    Returns:
        Backbone names. Empty when nothing matches.

    Examples:
        >>> list_backbones("osnet_x1")
        ['osnet_x1_0']
    """
```

Write the example as a doctest when it needs no download, dataset or video. The test suite does not collect doctests yet, so run yours before you push: `uv run pytest --doctest-modules src/reid/your_module.py`.

### Conventions of this package

- **Frames are BGR, image files are RGB.** `extract_embeddings` takes an OpenCV frame. `extract_embeddings_from_paths` reads files with Pillow. Say which one a new function expects.
- **Tensors stay inside the model.** Embeddings leave it as `float32` NumPy arrays of shape `(N, D)`, and everything in `reid.eval` is NumPy.
- **Embeddings are not normalized.** The distance function normalizes them when it needs to.
- **Preprocessing belongs to the weights.** Crop size, resize mode, interpolation, normalization and color order must match what the model was trained with. A small mismatch lowers accuracy without raising an error.
- **Evaluation is deterministic.** The same data and protocol must select the same queries and gallery for every model.

### Compatibility

The public API is every name in the `__all__` of `reid`, `reid.data`, `reid.eval` and `reid.architectures`, and every name in the [API reference](https://reid.roboflow.com/api/model/). A change is breaking when code that runs on the last release raises an error after it, or gets a different type, shape, value or meaning.

Do not make a breaking change without one of these, and say in the pull request which one applies:

- **A deprecation cycle**, which is the default. Keep the old behavior for at least three minor releases and emit a `DeprecationWarning` that names the replacement, the version that deprecated it and the version that removes it. A name deprecated in `0.2.0` can be removed in `0.5.0`.
- **Proof that the old behavior was wrong**: an incorrect result, a crash or corrupted data, shown by code that runs on the last release.
- **A maintainer's decision** to change it in a minor release, agreed in an issue first.

The changelog names every breaking change and says what to do about it.

Files written by `ReIDModel.save` are part of this promise: a folder saved by an earlier release must keep loading.

## Tests

```bash
uv run pytest -m "not slow"                    # what CI runs
uv run pytest tests/test_eval_metrics.py       # one file
uv run pytest -m slow                          # downloads real weights
```

- **Bug fixes** start with a test that fails without the fix. **New features** need tests for normal use, edge cases such as empty input, and the errors they raise.
- **No network.** Mock downloads, as `_mock_downloads` in `tests/test_model.py` does. A test that needs real weights gets `@pytest.mark.slow`, which CI does not run.
- **No datasets.** Write small synthetic crops to `tmp_path` with the helpers in `tests/crop_images.py`.
- **Arrange, act, assert.** Each test does one thing. Assert values, not only shapes, when the values are the behavior.
- **Group and parametrize.** Put related tests in a class named after what they test. Tests that differ only in their inputs become one `@pytest.mark.parametrize` test. Use `pytest.param(..., id="...")` when a case would get an unclear name, never a separate `ids` list.
- **Docstrings.** New tests get one line that describes the scenario, unless the name already says it all.
- **Reference parity.** A test that claims to match another implementation computes the reference result with that implementation instead of hardcoding numbers. Reference packages are development dependencies, never runtime ones.

## Add a model or an architecture

Agree on it in an issue first. The pull request then needs:

- **Where the weights come from**: a link to the source, the data they were trained on, and the license or terms of both. We cannot ship weights whose terms are unknown.
- **Evidence that they load correctly**: every weight tensor matches, and the scores on a public benchmark agree with the published ones. Include the command, the distance used and the numbers.
- **Matching preprocessing**, with a reference to the training configuration.
- **A warning** when the model was trained on data that makes a common use misleading, such as the test identities of a benchmark.
- **Tests**, and a row in the model tables of `README.md` and the documentation.

Pretrained names live in `src/reid/catalog.py`, and architectures in `src/reid/architectures/`.

## Documentation

The site is built with MkDocs from `docs/`, and the API reference comes from docstrings. Preview it with:

```bash
uv run --group docs mkdocs serve
```

Before you push, run the strict build that CI uses: `uv run --group docs mkdocs build --strict`.

- Add new public names to the matching page in `docs/api/`, and new pages to `nav` in `mkdocs.yml`.
- `README.md` is also the PyPI page. The build makes its relative links absolute, and a test checks that their targets exist.
- Merging to `main` publishes the site, so do not describe a feature before it is merged.
- Notebooks live in `docs/cookbooks/`. They must run from top to bottom on Colab, including their own installs and downloads.

### Changelog

Add an entry to [`CHANGELOG.md`](../CHANGELOG.md) for every change a user can notice, under an `## [Unreleased]` heading at the top. Create the heading if it is missing. Start with a bold summary and end with a link to the pull request, like the existing entries. Changes to tests, tooling, formatting or documentation need no entry.

## AI-assisted contributions

AI coding assistants are welcome. Point yours at [`AGENTS.md`](../AGENTS.md), which holds the project's instructions for them.

You remain the author. Read the whole diff, run the checks yourself, be able to explain every line, and answer the review yourself. Say in the pull request when an assistant wrote a substantial part of it.

## License

By contributing, you agree that your contributions are licensed under the [Apache 2.0 license](../LICENSE).
