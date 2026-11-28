"""What an M3 Ultra actually gets today, rehearsed by naming the GPU to MLX.

Plan items 3, 24, 25 and 27 of ``docs/plans/m3-ultra-96gb.md``.  The repo's support
matrix already promises an "M3 Ultra / Mac Studio" preview target (``mtplx/diagnostics.py``)
while no runner serves it, so every Ultra claim in the plan was, until now, untestable.

The finding that makes it testable, measured on this M5 on 2026-11-28: MLX reads
``MLX_METAL_GPU_ARCH`` when its Metal device initializes, so a process started with
``MLX_METAL_GPU_ARCH=applegpu_g15d`` reports an M3 Ultra GPU — ``gpu_architecture()``
says ``applegpu_g15d`` and ``nax_available()`` says no tensor units, on any Mac.
Two switches, and they are not interchangeable:

* ``MLX_METAL_GPU_ARCH`` changes what the machine *reports* (generation 15, Ultra class).
* ``MTPLX_FORCE_GPU_FAMILY_FALLBACK`` changes only what MTPLX *routes to*, and leaves the
  reported architecture alone.

And because the override is consumed at device init, it cannot be monkeypatched inside a
test process that has already touched the GPU: the rehearsal runs in a fresh interpreter.

What these tests then pin is the honest present, not an aspiration: on an Ultra-class GPU
every tensor-unit lane declines, declines **with its counter**, and the product it declines
to build gives bit-identical bits through the stock path.  Nothing here asserts that a lane
should engage — when one is measured open, this file changes only by moving a decline into
a receipt.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: The M3 Ultra's Metal architecture (``mtplx/kernels/hc_verify_read.py`` refuses it by class;
#: ``tests/test_nax_detect.py`` pins the tuple).
M3_ULTRA_ARCH = "applegpu_g15d"

_REHEARSAL_PROGRAM = f"""
import json

import mlx.core as mx

from mtplx import gpu_policy, nax_detect
from mtplx.kernels import hc_verify_read
from mtplx.models.inkling import attention
from mtplx.models.inkling.fast import library_gemm, nax_profile, prompt_flash
from mtplx.models.inkling.fast.routes import capture_counts

report = {{}}

report["architecture"] = nax_detect.gpu_architecture()
report["nax_hardware_available"] = nax_detect.nax_hardware_available()
report["nax_available"] = nax_detect.nax_available()

policy = gpu_policy.current_policy()
report["policy"] = policy.report()

# The verify read's own gate (item 27): MLX serves 2-15 row projections with the wide gemv
# from generation 15, but this read is only measured on the generation-17 Ultra.
report["hc_verify_read"] = list(hc_verify_read.device_route(report["architecture"]))

# The library-product gate (item 6/7): a matvec is the library's own launch at any
# generation; a two-dimensional product needs the matrix units this part does not have.
report["matvec_decline"] = library_gemm.product_tiles(1, 2048, 2048)[1]
report["product_decline"] = library_gemm.product_tiles(16, 1024, 2048)[1]
report["gpu_generation"] = library_gemm.gpu_generation()

# The RC6 profile lane (item 4): the decline must be counted and the stock product must
# give the same bits the launch would have given.
rel = (mx.random.normal((1, 16, 24, 16), key=mx.random.key(7)) * 3).astype(mx.bfloat16)
basis = (mx.random.normal((16, 1024), key=mx.random.key(11)) * 0.3).astype(mx.bfloat16)
mx.eval(rel, basis)
want = rel @ basis
with capture_counts() as counts:
    got = nax_profile.profile(rel, basis, lambda: want)
mx.eval(got, want)
report["nax_counts"] = dict(counts)
report["nax_bits_equal_stock"] = bool(
    got.shape == want.shape and got.dtype == want.dtype
    and mx.array_equal(mx.contiguous(got).view(mx.uint16), mx.contiguous(want).view(mx.uint16)).item()
)

# The Inkling attention product gates (item 24): the cell a qualification has to be recorded
# against, and the fact that no product experiment is authorized on it today.
report["metal_identity"] = list(attention._metal_identity())
report["prefill_trial_device"] = list(attention._PREFILL_TRIAL_DEVICE)
report["measured_ranges_empty"] = not attention._MEASURED_RANGES

query = mx.zeros((1, 24, 64, 128), mx.bfloat16)
key = mx.zeros((1, 8, 256, 128), mx.bfloat16)
value = mx.zeros((1, 8, 256, 128), mx.bfloat16)
profiles = mx.zeros((1, 64, 24, 8), mx.bfloat16)
sink = mx.zeros((1, 64, 24), mx.bfloat16)
mx.eval(query, key, value, profiles, sink)
report["auto_decline"] = attention._decline_reason("streamed", "auto", (query, key, value, profiles, sink), 1024)

# The prompt read's watchdog widths (item 9): generation 15 is priced with the M3/M4 budget,
# not the M1/M2 one, and a long full-attention dispatch splits the key axis.
report["prompt_gpu_generation"] = prompt_flash.gpu_generation(report["architecture"])
report["key_split_1024"] = prompt_flash.key_split_plan(2048, 1024, 0, launch_form="simd", architecture=report["architecture"])
report["key_split_24576"] = prompt_flash.key_split_plan(2048, 24576, 0, launch_form="simd", architecture=report["architecture"])
# The same prompt on the oldest budget this repo knows, so the difference these tests
# claim is the generations' and not an artifact of the shape (item 9's question).
report["key_split_24576_on_an_m2"] = prompt_flash.key_split_plan(2048, 24576, 0, launch_form="simd", architecture="applegpu_g14s")

print(json.dumps(report))
"""


@pytest.fixture(scope="module")
def ultra() -> dict:
    """A fresh interpreter that has been told, before MLX loads, that its GPU is an M3 Ultra."""

    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("the rehearsal asks the Metal device what it reports")

    env = {**os.environ, "MLX_METAL_GPU_ARCH": M3_ULTRA_ARCH, "PYTHONPATH": str(ROOT), "PYTHONNOUSERSITE": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _REHEARSAL_PROGRAM],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout)


def test_the_machine_reports_an_ultra_gpu_without_tensor_units(ultra):
    assert ultra["architecture"] == M3_ULTRA_ARCH
    assert ultra["nax_hardware_available"] is False
    assert ultra["nax_available"] is False
    assert ultra["gpu_generation"] == 15


def test_the_ultra_is_recognized_as_a_class_and_not_only_as_a_name(ultra):
    policy = ultra["policy"]
    assert policy["variant"] == "d"
    assert policy["is_ultra"] is True
    assert policy["generation"] == 15
    assert policy["architecture_provenance"] == "env"
    assert policy["tensor_units_by_architecture"] is False
    assert policy["is_high_bandwidth"] is False
    # A rehearsal names a GPU, not a machine: this Mac's part is an M5, so the 819 GB/s
    # figure published for an M3 Ultra does not attach to it.  A real Ultra names itself
    # through sysctl and picks the figure up (tests/test_m3_ultra_hardware.py).
    assert policy["published_memory_bandwidth_gb_s"] is None
    assert policy["memory_bandwidth_provenance"] == "none"
    # And either way the figure authorizes nothing.
    assert policy["lane_authorizations"] == []


def test_the_hyper_connection_read_keeps_the_stock_chain_on_an_early_ultra(ultra):
    engaged, reason = ultra["hc_verify_read"]
    assert engaged is False
    assert "Ultra" in reason


def test_the_library_products_decline_by_reason_not_by_silence(ultra):
    assert ultra["matvec_decline"] is None  # the library's own matvec launch, any generation
    assert ultra["product_decline"] == (
        "no matrix units: the library's product here is its simdgroup-matrix form (not twinned yet)"
    )


def test_the_rc6_profile_lane_declines_counted_and_gives_the_same_bits(ultra):
    assert ultra["nax_bits_equal_stock"] is True
    assert ultra["nax_counts"].get("fallback.nax_profile.no_matrix_units", 0) >= 1, ultra["nax_counts"]


def test_no_attention_product_experiment_is_authorized_on_this_ultra(ultra):
    assert ultra["measured_ranges_empty"] is True
    assert ultra["auto_decline"] == "unqualified"
    # The cell item 24 asks a receipt to be recorded against, in the shape the gate reads it.
    assert ultra["metal_identity"][1] == M3_ULTRA_ARCH
    assert ultra["metal_identity"] != ultra["prefill_trial_device"]


def test_the_ultra_is_priced_with_the_m3_m4_watchdog_budget_not_the_m1_m2_one(ultra):
    assert ultra["prompt_gpu_generation"] == 15
    # A 1024-key full-attention dispatch fits the budget whole; a 24576-key one is split.
    assert ultra["key_split_1024"] == [[0, 32]]
    assert len(ultra["key_split_24576"]) > 1
    # Generation 15 splits the same prompt into fewer dispatches than generation 14 does:
    # the Ultra is priced as an M3/M4 here, which is what item 9 asks a receipt to confirm
    # or deny for a dual-die part.
    assert len(ultra["key_split_24576"]) < len(ultra["key_split_24576_on_an_m2"])
