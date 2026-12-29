# Security Policy

## Supported versions

Security fixes go into the latest release. Fixes for older versions are at the maintainers' discretion.

## Report a vulnerability

Do not open a public issue. Write to **security@roboflow.com** and include what you have of:

- a description of the problem and its impact
- steps to reproduce it, or a proof of concept
- the affected `reid` version, your environment and relevant logs

We aim to acknowledge a report within a few days and will agree on a disclosure date with you.

## Loading weights safely

A PyTorch checkpoint (`.pth`, `.pt`) can contain a pickle payload that runs code when it is loaded. `reid` first loads such a file with `weights_only=True`. When that fails, what happens next depends on where the file came from:

| Source                                              | When the safe load fails                                             |
| :-------------------------------------------------- | :------------------------------------------------------------------- |
| `http://`, `https://`                               | Raises an error                                                      |
| `hf://`, `gd://`, a local path or a model directory | Warns, then loads with `weights_only=False`, which can run code      |
| Any `.safetensors` file                             | Does not apply: the format holds only tensors and is never unpickled |

- Prefer `.safetensors`, which `ReIDModel.save` writes.
- Load `.pth` and `.pt` files only from sources you trust.
- Keep PyTorch up to date. Versions before 2.6 have a [known flaw](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6) that lets a crafted file run code even with `weights_only=True`.
