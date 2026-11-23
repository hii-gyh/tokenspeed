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

"""Behavior tests for the serving-container identity collector."""

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import collect_v41_runtime_identity as collector  # noqa: E402


def test_absent_package_is_recorded_as_null_not_raised():
    versions = collector.package_versions(("definitely-not-an-installed-package",))

    assert versions == {"definitely-not-an-installed-package": None}


def test_environment_keeps_ascend_variables_and_redacts_secrets(monkeypatch):
    monkeypatch.setenv("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.2.1")
    monkeypatch.setenv("TOKENSPEED_HF_TOKEN", "do-not-serialize")
    monkeypatch.setenv("UNRELATED_VARIABLE", "ignored")

    recorded = collector.environment()

    assert recorded["ASCEND_HOME_PATH"] == "/usr/local/Ascend/cann-9.2.1"
    assert recorded["TOKENSPEED_HF_TOKEN"] == "<redacted>"
    assert "UNRELATED_VARIABLE" not in recorded
    assert "do-not-serialize" not in json.dumps(recorded)


def test_loaded_libraries_reports_mapped_vendor_objects_only(tmp_path):
    maps = tmp_path / "maps"
    maps.write_text(
        "\n".join(
            [
                "7f000000-7f001000 r-xp 00000000 08:01 1 /usr/lib/libc.so.6",
                "7f100000-7f101000 r-xp 00000000 08:01 2 "
                "/usr/local/Ascend/cann-9.2.1/lib64/libopapi_transformer.so",
                "7f200000-7f201000 r-xp 00000000 08:01 3 "
                "/vllm-workspace/vllm-ascend/vllm_ascend/vllm_ascend_C.so",
                "[vdso]",
            ]
        ),
        encoding="utf-8",
    )

    libraries = collector.loaded_libraries(str(maps))

    assert libraries == [
        "/usr/local/Ascend/cann-9.2.1/lib64/libopapi_transformer.so",
        "/vllm-workspace/vllm-ascend/vllm_ascend/vllm_ascend_C.so",
    ]


def test_module_paths_separate_importable_from_unexpected(tmp_path):
    paths = collector.module_paths(("json", "definitely_not_importable_xyz"))

    assert str(paths["json"]).endswith("__init__.py")
    assert "json" in str(paths["json"])
    assert str(paths["definitely_not_importable_xyz"]).startswith("NOT_IMPORTED")


def test_identity_payload_scope_names_the_serving_process(tmp_path, monkeypatch):
    monkeypatch.setattr(collector, "loaded_libraries", lambda: ["libopapi.so"])

    payload = collector.identity_payload()

    assert payload["scope"] == "serving_process"
    assert payload["loaded_libraries"] == ["libopapi.so"]
    assert "torch" in payload["packages"]
    assert "tokenspeed_kernel_npu" in payload["modules"]
