# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Record the serving container's runtime identity as JSON.

Run this *inside* the serving container so the recorded packages, module paths
and loaded libraries describe the process that actually served the benchmark,
not the host that drove it. ``bench_v41_steady.py --serving-identity`` merges
this payload into the run manifest, which is what makes two benchmark JSON
files comparable evidence.

    nerdctl exec <container> bash /logs/run_probe.sh \
        /logs/collect_v41_runtime_identity.py --out /logs/serving-identity.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGE_NAMES = (
    "torch",
    "torch-npu",
    "tokenspeed",
    "tokenspeed-kernel",
    "tokenspeed-kernel-npu",
    "vllm",
    "vllm-ascend",
    "cann-ops-transformer",
    "triton",
    "triton-ascend",
)
MODULE_NAMES = (
    "torch",
    "torch_npu",
    "vllm",
    "vllm_ascend",
    "vllm_ascend.vllm_ascend_C",
    "cann_ops_transformer",
    "tokenspeed",
    "tokenspeed_kernel",
    "tokenspeed_kernel_npu",
)
ENV_PREFIXES = ("ASCEND_", "CANN_", "HCCL_", "TOKENSPEED_")
SENSITIVE_ENV_PARTS = ("PASSWORD", "TOKEN", "SECRET", "KEY", "COOKIE")
# Vendor op libraries that distinguish one execution engine from another.
LIBRARY_HINTS = (
    "libopapi",
    "libtorch_npu",
    "libnpu_",
    "vllm_ascend_C",
    "cann_ops_transformer",
    "libtokenspeed",
    "libhccl",
)


def package_versions(names: tuple[str, ...] = PACKAGE_NAMES) -> dict[str, Any]:
    """Read installed distributions without importing them."""
    versions: dict[str, Any] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
        except Exception as exc:  # noqa: BLE001 - identity must never fail
            versions[name] = f"{type(exc).__name__}: {exc}"
    return versions


def module_paths(names: tuple[str, ...] = MODULE_NAMES) -> dict[str, Any]:
    """Import each module and report where it resolved from.

    Passing ``None`` for a module that is not importable returns
    ``NOT_IMPORTED``, which lets the reader tell "absent" apart from
    "imported from an unexpected path".
    """
    paths: dict[str, Any] = {}
    for name in names:
        try:
            module = __import__(name, fromlist=["__file__"])
        except Exception as exc:  # noqa: BLE001
            paths[name] = f"NOT_IMPORTED: {type(exc).__name__}: {exc}"
            continue
        paths[name] = getattr(module, "__file__", None) or "builtin"
    return paths


def environment() -> dict[str, str]:
    """Record the non-secret serving variables that change kernel behaviour."""
    recorded: dict[str, str] = {}
    for name, value in sorted(os.environ.items()):
        if not name.startswith(ENV_PREFIXES):
            continue
        recorded[name] = (
            "<redacted>"
            if any(part in name.upper() for part in SENSITIVE_ENV_PARTS)
            else value
        )
    return recorded


def loaded_libraries(
    maps_path: str = "/proc/self/maps", hints: tuple[str, ...] = LIBRARY_HINTS
) -> list[str]:
    """List the vendor libraries this process has mapped.

    The mapped set is stronger evidence than an import: ``vllm_ascend_C`` may
    reside on disk yet never be loaded by the serving process.
    """
    try:
        text = Path(maps_path).read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        return [f"UNREADABLE: {type(exc).__name__}: {exc}"]
    seen = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        path = parts[5]
        if "/" not in path:
            continue
        if any(hint in path for hint in hints):
            seen.add(path)
    return sorted(seen)


def identity_payload() -> dict[str, Any]:
    return {
        "scope": "serving_process",
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": package_versions(),
        "modules": module_paths(),
        "environment": environment(),
        "loaded_libraries": loaded_libraries(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = identity_payload()
    args.out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
