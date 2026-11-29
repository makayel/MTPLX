"""Does the generation-15 gate say the right thing on a generation-15 Mac?

Run it from the lane checkout with a python that has MLX, e.g. on studio01:

    cd ~/work/mtplx-m3ultra && PYTHONPATH=$PWD /opt/homebrew/var/mtplx/venv-2.13.3/bin/python \
        scripts/inkling_m3_ultra_gate_probe.py

A probe, not an arm: it builds the profile's operands directly (no model, no pack, no server), calls
the lane once with the candidate switch unset and once with it set to ``simd``, and records what the
gate answered, what was counted, whether the caller received the library product's bits, and what (if
anything) was judged. Nothing here is a speed measurement and nothing here claims one; the question is
only whether a real ``applegpu_g15d`` part is refused by the right name.
"""

from __future__ import annotations

import json
import os
import sys
import time

import mlx.core as mx

from mtplx import gpu_policy
from mtplx.models.inkling.fast import nax_profile
from mtplx.models.inkling.fast.library_gemm import gpu_generation
from mtplx.models.inkling.fast.routes import capture_counts


def operands(rows: int, k: int, columns: int, seed: int):
    k1, k2 = mx.random.split(mx.random.key(seed))
    rel = (mx.random.normal((1, rows, 24, k), key=k1) * 3).astype(mx.bfloat16)
    basis = (mx.random.normal((k, columns), key=k2) * 0.3).astype(mx.float32)
    mx.eval(rel, basis)
    return rel, basis


def same_bits(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool(
        mx.array_equal(mx.contiguous(a).view(mx.uint16), mx.contiguous(b).view(mx.uint16)).item())


def attempt(rows: int, columns: int, asked: str) -> dict:
    rel, basis = operands(rows, 16, columns, seed=7 * rows + 3)
    want = rel @ basis.astype(rel.dtype)
    os.environ.pop(nax_profile.CANDIDATE_ENV, None)
    if asked:
        os.environ[nax_profile.CANDIDATE_ENV] = asked
    nax_profile._VERDICT.clear()
    with capture_counts() as counts:
        got = nax_profile.profile(rel, basis, lambda: want)
    return {
        "asked": asked or "(unset)",
        "rows": rows,
        "columns": columns,
        "gate": list(nax_profile.profile_form()),
        "fallback": {key: value for key, value in counts.items() if key.startswith("fallback.nax_profile")},
        "library_bits_served": same_bits(got, want),
        "verdicts": {repr(key): value for key, value in nax_profile._VERDICT.items()},
    }


def main() -> int:
    info = mx.device_info(mx.gpu)
    policy = gpu_policy.current_policy()
    out = {
        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "device_info": info,
        "gpu_generation": gpu_generation(),
        "policy": policy.describe(),
        "lane_source": nax_profile.__file__,
        "candidate_source_present": nax_profile._SOURCE_SIMD is not None,
        "cases": [attempt(rows, 1024, asked) for rows in (2048, 32) for asked in ("", "simd")],
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
