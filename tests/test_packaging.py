# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Conversion of README links for the package description."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def build_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("reid_setup", ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "[license](LICENSE)",
            "[license](https://github.com/roboflow/re-ID/blob/1.2.3/LICENSE)",
            id="file",
        ),
        pytest.param(
            "[guide](docs/guide.md#usage)",
            "[guide](https://github.com/roboflow/re-ID/blob/1.2.3/docs/guide.md#usage)",
            id="file-with-anchor",
        ),
        pytest.param(
            "![plot](docs/plot.png)",
            "![plot](https://raw.githubusercontent.com/roboflow/re-ID/1.2.3/docs/plot.png)",
            id="markdown-image",
        ),
        pytest.param(
            '<a href="LICENSE"><img src="docs/plot.webp"></a>',
            '<a href="https://github.com/roboflow/re-ID/blob/1.2.3/LICENSE">'
            '<img src="https://raw.githubusercontent.com/roboflow/re-ID/1.2.3/docs/plot.webp"></a>',
            id="html",
        ),
        pytest.param("[models](#models)", "[models](#models)", id="anchor-unchanged"),
        pytest.param("[site](https://example.com/a.png)", "[site](https://example.com/a.png)", id="url-unchanged"),
        pytest.param("[mail](mailto:a@example.com)", "[mail](mailto:a@example.com)", id="mailto-unchanged"),
    ],
)
def test_absolute_links(build_script: ModuleType, source: str, expected: str) -> None:
    assert build_script.absolute_links(source, ref="1.2.3") == expected


def test_readme_targets_exist_and_are_converted(build_script: ModuleType) -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = [match.group(2).partition("#")[0] for match in build_script.RELATIVE_TARGET.finditer(readme)]
    assert targets, "README.md has no relative links left to convert"
    assert [target for target in targets if not (ROOT / target).is_file()] == []

    converted = build_script.absolute_links(readme, ref="1.2.3")
    assert build_script.RELATIVE_TARGET.search(converted) is None


def test_read_version_requires_a_static_version(build_script: ModuleType) -> None:
    assert build_script.read_version('[project]\nname = "reid"\nversion = "1.2.3rc1"\n') == "1.2.3rc1"
    with pytest.raises(RuntimeError, match="no static version"):
        build_script.read_version('[project]\ndynamic = ["version"]\n')
