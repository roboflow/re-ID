# ------------------------------------------------------------------------
# re-ID
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Build the package description from README.md with absolute links.

README.md links to files in this repository by relative path, which GitHub resolves but PyPI does not. The build
rewrites those paths to GitHub URLs of the release tag, so the page of a published version keeps working after a file
is renamed or moved on ``main``. All other metadata lives in ``pyproject.toml``.

The code stays in this file because the wheel is built from the source distribution, which has no other build scripts.
"""

from __future__ import annotations

import re
from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).resolve().parent
REPOSITORY = "roboflow/re-ID"
MEDIA_SUFFIXES = (".gif", ".jpeg", ".jpg", ".mp4", ".png", ".svg", ".webp")

# Target of a Markdown link or image, or of an HTML `src` or `href`. Skips anchors, root paths and URLs with a scheme.
RELATIVE_TARGET = re.compile(r"""(\]\(|\b(?:src|href)=["'])(?![#/]|[a-z][a-z0-9+.-]*:)([^)"'\s]+)""", re.IGNORECASE)


def read_version(pyproject: str) -> str:
    """Return the version declared in the text of ``pyproject.toml``.

    Python 3.10 has no ``tomllib``, so the line is matched directly.
    """
    match = re.search(r'^version = "([^"]+)"$', pyproject, re.MULTILINE)
    if match is None:
        raise RuntimeError("pyproject.toml declares no static version")
    return match.group(1)


def absolute_links(markdown: str, ref: str) -> str:
    """Rewrite repository-relative targets in ``markdown`` to GitHub URLs at the git reference ``ref``.

    Examples:
        >>> absolute_links("[license](LICENSE)", ref="0.1.0")
        '[license](https://github.com/roboflow/re-ID/blob/0.1.0/LICENSE)'
    """

    def to_url(match: re.Match[str]) -> str:
        opening, target = match.groups()
        path = target.partition("#")[0]
        if path.lower().endswith(MEDIA_SUFFIXES):
            return f"{opening}https://raw.githubusercontent.com/{REPOSITORY}/{ref}/{target}"
        return f"{opening}https://github.com/{REPOSITORY}/blob/{ref}/{target}"

    return RELATIVE_TARGET.sub(to_url, markdown)


if __name__ == "__main__":
    # Release tags are the bare version, for example `0.1.0`.
    version = read_version((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    setup(
        long_description=absolute_links((ROOT / "README.md").read_text(encoding="utf-8"), ref=version),
        long_description_content_type="text/markdown",
    )
