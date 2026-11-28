"""An M3 Ultra is a recognized machine in the hardware report, and its closed lanes say why.

Plan items 1 and 2 of ``docs/plans/m3-ultra-96gb.md``.  Before, the only Ultra
facts in ``inspect_hardware()`` were a chip string and a warning sentence no code
read; ``memory_bandwidth_class_gb_s`` was filled for one part only, by matching
the name.  What these tests pin:

* the Ultra-class part gets a variant, a class, its cores and its bandwidth, and
  they come from the GPU read when a GPU can be asked;
* the sentence is now produced by that policy, so the diagnostic and the engine
  cannot disagree about which machine is being described;
* it still says the tensor-unit lanes stay closed, and the report still refuses
  to claim the M5 eligibility an Ultra does not have;
* a part that merely shares a generation with a figured part borrows nothing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import mtplx.hardware as hardware

ROOT = Path(__file__).resolve().parents[1]

_M3_ULTRA_ARCH = "applegpu_g15d"


def _pretend(
    monkeypatch,
    chip: str,
    *,
    architecture: str | None,
    gpu_cores: int,
    memory_bytes: int,
    macos: str = "26.4",
) -> None:
    """Answer every probe this module makes with a stated machine."""

    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hardware, "_hardware_json", lambda: {"SPHardwareDataType": [{"chip_type": chip}]})
    monkeypatch.setattr(
        hardware,
        "_display_json",
        lambda: {"SPDisplaysDataType": [{"sppci_model": chip, "sppci_cores": gpu_cores}]},
    )
    monkeypatch.setattr(hardware, "_metal_architecture", lambda: architecture)

    def run_text(*cmd, **_kwargs):
        if "machdep.cpu.brand_string" in cmd:
            return chip
        if "hw.memsize" in cmd:
            return str(memory_bytes)
        if cmd and cmd[0] == "sw_vers":
            return macos
        return ""

    monkeypatch.setattr(hardware, "_run_text", run_text)
    monkeypatch.setattr(hardware, "_dist_version", lambda name: "0.32.2" if name == "mlx" else "0.31.3")


def _m3_ultra(monkeypatch, architecture: str | None = _M3_ULTRA_ARCH) -> dict:
    _pretend(monkeypatch, "Apple M3 Ultra", architecture=architecture, gpu_cores=80, memory_bytes=96 * 1024**3)
    return hardware.inspect_hardware()


def test_the_ultra_reports_its_class_its_cores_and_its_bandwidth(monkeypatch):
    report = _m3_ultra(monkeypatch)
    assert report["gpu_variant"] == "d"
    assert report["gpu_is_ultra"] is True
    assert report["gpu_cores"] == 80
    assert report["gpu_part"] == "m3 ultra"
    assert report["gpu_architecture"] == _M3_ULTRA_ARCH
    assert report["gpu_architecture_provenance"] == "metal"
    assert report["memory_bandwidth_class_gb_s"] == 819
    assert report["memory_bandwidth_provenance"] == "published"
    assert report["gpu_high_bandwidth"] is True


def test_the_ultra_is_not_eligible_for_the_m5_report(monkeypatch):
    report = _m3_ultra(monkeypatch)
    assert report["m5_neural_accelerator_eligible"] is False
    assert report["hardware_acceleration_eligible"] is False
    assert report["apple_silicon_generation"] == "m3"


def test_the_ultra_warning_is_the_policy_speaking(monkeypatch):
    report = _m3_ultra(monkeypatch)
    policy_line = report["gpu_policy"]["summary"]
    warnings = [warning for warning in report["warnings"] if warning.startswith(policy_line)]
    assert warnings, report["warnings"]
    sentence = warnings[0]
    # The same words the engine holds, not a hand-written paraphrase of them.
    assert sentence.startswith(policy_line)
    assert "819 GB/s published" in sentence
    assert "no tensor units" in sentence
    assert "reason to measure, not a reason to enable" in sentence


def test_an_ultra_with_no_gpu_read_says_it_was_named_not_measured(monkeypatch):
    report = _m3_ultra(monkeypatch, architecture=None)
    assert report["gpu_architecture"] is None
    assert report["gpu_architecture_provenance"] == "name"
    assert report["gpu_is_ultra"] is True
    assert report["memory_bandwidth_class_gb_s"] == 819


def test_a_base_m5_does_not_borrow_the_max_figure_or_the_ultra_class(monkeypatch):
    _pretend(monkeypatch, "Apple M5", architecture="applegpu_g17g", gpu_cores=10, memory_bytes=32 * 1024**3)
    report = hardware.inspect_hardware()
    assert report["gpu_is_ultra"] is False
    assert report["gpu_variant"] == "g"
    assert report["memory_bandwidth_class_gb_s"] is None
    assert report["gpu_high_bandwidth"] is False
    assert not [warning for warning in report["warnings"] if "Ultra-class" in warning]
    # This build's own Mac is still the tensor-unit machine it was before.
    assert report["m5_neural_accelerator_eligible"] is True


def test_the_m5_max_figure_stays_where_it_was(monkeypatch):
    _pretend(monkeypatch, "Apple M5 Max", architecture="applegpu_g17s", gpu_cores=32, memory_bytes=128 * 1024**3)
    report = hardware.inspect_hardware()
    assert report["memory_bandwidth_class_gb_s"] == 614
    assert report["memory_bandwidth_provenance"] == "published"
    assert report["gpu_is_ultra"] is False


def test_an_ultra_newer_than_this_build_knows_keeps_the_class_and_loses_the_figure(monkeypatch):
    _pretend(monkeypatch, "Apple M7 Ultra", architecture="applegpu_g19d", gpu_cores=80, memory_bytes=128 * 1024**3)
    report = hardware.inspect_hardware()
    assert report["gpu_variant"] == "d"
    assert report["gpu_is_ultra"] is True
    # A figure published for an M3 Ultra is not a figure for a part this build
    # has never seen, however similar the two look by class.
    assert report["memory_bandwidth_class_gb_s"] is None
    assert any("newer than this MTPLX build knows" in warning for warning in report["warnings"])


@pytest.mark.parametrize("architecture", [_M3_ULTRA_ARCH, None])
def test_the_policy_block_is_json_ready_on_a_machine_carrying_it(monkeypatch, architecture):
    report = _m3_ultra(monkeypatch, architecture=architecture)
    payload = json.loads(json.dumps(report))
    assert payload["gpu_policy"]["lane_authorizations"] == []
    assert payload["gpu_policy"]["generation"] == 15


def test_default_model_detection_carries_the_ultra_flag_without_touching_the_gpu(monkeypatch):
    _pretend(monkeypatch, "Apple M3 Ultra", architecture=_M3_ULTRA_ARCH, gpu_cores=80, memory_bytes=96 * 1024**3)
    detected = hardware.detect_apple_silicon()
    assert detected["gpu_part"] == "m3 ultra"
    assert detected["gpu_is_ultra"] is True
    assert detected["memory_gib"] == 96.0


def test_doctor_names_the_ultra_when_a_runner_rehearses_one():
    """The Ultra read is not only an internal key: ``mtplx doctor`` has to say it, so an owner
    (and a CI rehearsal) sees the class and which reading produced it.  Run in a fresh
    interpreter because MLX consumes ``MLX_METAL_GPU_ARCH`` when its device initializes.
    """

    env = {**os.environ, "MLX_METAL_GPU_ARCH": _M3_ULTRA_ARCH, "PYTHONNOUSERSITE": "1"}
    proc = subprocess.run(
        [sys.executable, "-m", "mtplx.cli", "doctor", "--json"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    checks = json.loads(proc.stdout)["diagnostics"]["checks"]
    gpu = next(check for check in checks if check["id"] == "gpu.identity")
    observed = gpu["observed"]
    assert observed["architecture"] == _M3_ULTRA_ARCH
    assert observed["variant"] == "d" and observed["is_ultra"] is True
    assert observed["generation"] == 15
    assert observed["tensor_units_by_architecture"] is False
    assert observed["architecture_provenance"] == "env"
    assert observed["lane_authorizations"] == []
    assert "Ultra-class" in observed["summary"]
    # A named machine is not a measured one, so the check passes and stays uncritical.
    assert gpu["status"] == "pass"
