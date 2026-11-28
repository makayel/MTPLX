"""The GPU class, its published bandwidth, and what neither of them authorizes.

``mtplx/gpu_policy.py`` exists because a sentence in ``mtplx/hardware.py`` was
never read by anything: an M3 Ultra was gated, reported and refused on a bare
generation number, exactly like a 10-core M3.  These tests pin the reading rules
the plan asks for (``docs/plans/m3-ultra-96gb.md`` items 1 and 2) before any lane
is allowed to consume them:

* the class comes from the Metal architecture, the name is only a fallback and
  says so;
* a published bandwidth belongs to the part it was published for, so an M5 base
  never inherits the M5 Max's figure;
* an Ultra-class part is high-bandwidth **and** tensor-unit-free, which is the
  whole point of the original warning;
* nothing here opens a lane: the authorization list stays empty.
"""

from __future__ import annotations

import platform

import pytest

from mtplx import gpu_policy

_M3_ULTRA = "applegpu_g15d"
_M5_MAX = "applegpu_g17s"
_M5_BASE = "applegpu_g17g"


@pytest.mark.parametrize(
    ("architecture", "expected"),
    [
        ("applegpu_g13s", (13, "s")),  # M1
        ("applegpu_g16s", (16, "s")),  # M4
        (_M3_ULTRA, (15, "d")),  # M3 Ultra, the plan's machine
        (_M5_MAX, (17, "s")),  # the part the Inkling receipts were measured on
        (_M5_BASE, (17, "g")),  # this build's own Mac: a variant no fixture used
        ("APPLEGPU_G15D", (15, "d")),  # the letter is read case-insensitively
    ],
)
def test_a_gpu_architecture_reads_a_generation_and_a_variant(architecture, expected):
    assert gpu_policy.parse_gpu_architecture(architecture) == expected


@pytest.mark.parametrize("architecture", [None, "", "Apple M5", "applegpu_g15x", "applegpu_g1s", 7])
def test_an_unreadable_architecture_reads_as_unknown(architecture):
    assert gpu_policy.parse_gpu_architecture(architecture) is None


def test_the_ultra_class_is_recognized_and_is_not_a_tensor_unit_part():
    policy = gpu_policy.policy_for(_M3_ULTRA, chip="Apple M3 Ultra", gpu_cores=80)
    assert policy.variant == gpu_policy.ULTRA_VARIANT
    assert policy.is_ultra is True
    assert policy.generation == 15
    assert policy.tensor_units_by_architecture is False
    assert policy.is_high_bandwidth is True
    assert policy.published_bandwidth_gb_s == 819
    assert policy.bandwidth_provenance == "published"
    assert policy.gpu_cores == 80


def test_a_base_m5_has_the_tensor_units_and_not_the_max_bandwidth():
    base = gpu_policy.policy_for(_M5_BASE, chip="Apple M5", gpu_cores=10)
    max_ = gpu_policy.policy_for(_M5_MAX, chip="Apple M5 Max", gpu_cores=32)
    assert base.tensor_units_by_architecture is True
    # The same generation and a single-die letter do not make two parts the same
    # machine: 614 GB/s is Apple's M5 Max figure and only travels with that name.
    assert max_.published_bandwidth_gb_s == 614
    assert base.published_bandwidth_gb_s is None
    assert base.bandwidth_provenance == "none"
    assert base.is_high_bandwidth is False


def test_a_part_this_build_has_no_figure_for_stays_unfigured():
    policy = gpu_policy.policy_for("applegpu_g16d", chip="Apple M4 Ultra", gpu_cores=32)
    assert policy.is_ultra is True
    assert policy.published_bandwidth_gb_s is None
    assert policy.bandwidth_provenance == "none"
    assert policy.is_high_bandwidth is False


@pytest.mark.parametrize(
    ("chip", "expected"),
    [
        ("Apple M3 Ultra", "m3 ultra"),
        ("Apple M5 Max", "m5 max"),
        ("Apple M4 Pro", "m4 pro"),
        ("Apple M5", "m5"),
        ("Apple M1 Ultra", "m1 ultra"),
        ("Apple processor", ""),
        ("", ""),
    ],
)
def test_the_part_designation_keeps_the_class_word_that_a_figure_belongs_to(chip, expected):
    assert gpu_policy.part_name(chip) == expected


def test_a_name_without_a_class_word_carries_no_vendor_figure():
    assert gpu_policy.published_bandwidth_gb_s("m5") is None
    assert gpu_policy.published_bandwidth_gb_s("m3 ultra") == 819


def test_a_name_derived_policy_says_it_was_derived_from_a_name():
    policy = gpu_policy.policy_for(None, chip="Apple M3 Ultra", gpu_cores=80)
    assert policy.architecture is None
    assert policy.architecture_provenance == "name"
    assert policy.is_ultra is True
    # A name cannot state the generation the compiler targeted, only the M-series
    # number, so the generation it reports is the repo's mapping of that number.
    assert policy.generation == 15


def test_the_rehearsal_read_is_labelled_as_the_rehearsal(monkeypatch):
    monkeypatch.setenv("MLX_METAL_GPU_ARCH", _M3_ULTRA)
    policy = gpu_policy.policy_for(_M3_ULTRA, chip="Apple M5", gpu_cores=10)
    assert policy.architecture_provenance == "env"
    assert policy.is_ultra is True
    assert policy.generation == 15


def test_an_unparsable_architecture_with_a_usable_name_falls_back_to_the_name():
    policy = gpu_policy.policy_for("applegpu_g15x", chip="Apple M3 Ultra", gpu_cores=80)
    assert policy.architecture_provenance == "name"
    assert policy.is_ultra is True


@pytest.mark.parametrize(
    ("architecture", "chip"),
    [("applegpu_g15x", ""), (None, ""), (None, "Apple processor"), ("", "Apple processor")],
)
def test_a_machine_that_cannot_be_read_names_its_reason(architecture, chip):
    policy = gpu_policy.policy_for(architecture, chip=chip)
    assert policy.variant is None
    assert policy.is_ultra is False
    assert policy.published_bandwidth_gb_s is None
    assert policy.tensor_units_by_architecture is False
    assert policy.unknown_reason


def test_a_reading_failure_never_authorizes_a_lane():
    for policy in (
        gpu_policy.policy_for(_M3_ULTRA, chip="Apple M3 Ultra", gpu_cores=80),
        gpu_policy.policy_for(_M5_MAX, chip="Apple M5 Max", gpu_cores=32),
        gpu_policy.policy_for(None, chip="Apple M4 Ultra"),
        gpu_policy.policy_for(None, chip=""),
    ):
        assert policy.report()["lane_authorizations"] == []


def test_the_phone_variant_needs_its_own_generation_floor():
    assert gpu_policy.tensor_units_at(17, gpu_policy.PHONE_VARIANT) is False
    assert gpu_policy.tensor_units_at(18, gpu_policy.PHONE_VARIANT) is True
    assert gpu_policy.tensor_units_at(17, "s") is True
    assert gpu_policy.tensor_units_at(0, None) is False


def test_the_one_line_a_refusal_prints_names_the_machine_and_its_provenance():
    ultra = gpu_policy.policy_for(_M3_ULTRA, chip="Apple M3 Ultra", gpu_cores=80)
    line = ultra.describe()
    assert "applegpu_g15d" in line
    assert "Ultra-class" in line
    assert "no tensor units" in line
    assert "819 GB/s published" in line
    unknown = gpu_policy.policy_for(None, chip="").describe()
    assert unknown.startswith("unknown GPU (")


def test_the_report_is_json_ready_and_carries_the_summary(monkeypatch):
    import json

    policy = gpu_policy.policy_for(_M3_ULTRA, chip="Apple M3 Ultra", gpu_cores=80)
    payload = json.loads(json.dumps(policy.report()))
    assert payload["summary"] == policy.describe()
    assert payload["is_ultra"] is True
    assert payload["memory_bandwidth_provenance"] == "published"


def test_current_policy_names_the_machine_and_not_only_the_silicon(monkeypatch):
    """The architecture says Ultra-class; only the part name carries the published figure.

    Found on the real Mac Studio: ``machine_facts()`` built from the architecture alone
    described ``applegpu_g15d`` correctly and dropped the 819 GB/s, because the figure is
    keyed on the part.  The policy now reads what the Mac calls itself.
    """

    monkeypatch.setenv("MLX_METAL_GPU_ARCH", _M3_ULTRA)
    monkeypatch.setattr(gpu_policy, "chip_name", lambda: "Apple M3 Ultra")
    policy = gpu_policy.current_policy()
    assert policy.part == "m3 ultra"
    assert policy.is_ultra is True
    assert policy.published_bandwidth_gb_s == 819
    assert policy.bandwidth_provenance == "published"
    assert policy.is_high_bandwidth is True
    assert policy.report()["lane_authorizations"] == []


@pytest.mark.skipif(platform.system() != "Darwin", reason="reads what this Mac calls itself")
def test_a_mac_can_name_its_own_part():
    name = gpu_policy.chip_name()
    assert name and gpu_policy.part_name(name)


def test_current_policy_falls_back_to_the_name_when_the_device_cannot_be_read(monkeypatch):
    monkeypatch.delenv("MLX_METAL_GPU_ARCH", raising=False)

    def explode():
        raise ModuleNotFoundError("blocked mlx")

    import mtplx.nax_detect as nax_detect

    monkeypatch.setattr(nax_detect, "gpu_architecture", explode)
    policy = gpu_policy.current_policy(chip="Apple M3 Ultra", gpu_cores=80)
    assert policy.architecture_provenance == "name"
    assert policy.is_ultra is True
