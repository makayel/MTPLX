"""Does the generation-15 candidate give the library's bits on a generation-15 Mac - and is it quicker?

Run it from the lane checkout with a python that has MLX, e.g. on studio01:

    cd ~/work/mtplx-m3ultra && PYTHONPATH=$PWD /opt/homebrew/var/mtplx/venv-2.13.3/bin/python \
        scripts/inkling_m3_ultra_gate_probe.py
    ... MTPLX_INKLING_NAX_PROFILE_SIMD_TILE=64,64,16,2,2 ...      # one of nax_profile.SIMD_TILES

A probe, not an arm: it builds the profile's operands directly (no model, no pack, no server touched),
calls the lane once with the candidate switch unset and once with it set to ``simd``, and records the
gate's answer, what was counted, whether the caller received the library product's bits, and what was
judged. Then it times the two launches on the shape that proved, per call, in the same process.

The timing is a launch cost, not a served throughput: nothing here is a tok/s measurement and nothing
here claims one - the tok/s question is the decode ladder's, with a server and a thermal window in
front of it. What this answers is narrower and prior: does our copy of the library's form agree with
the library's product bit for bit on this part, and how much does one call of each cost.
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

ROWS = (24, 2048 * 24)          # a decode step's visit, and a 2,048-line prompt's
COLUMNS = 1024


def operands(rows: int, columns: int, seed: int):
    k1, k2 = mx.random.split(mx.random.key(seed))
    rel = (mx.random.normal((rows, 16), key=k1) * 3).astype(mx.bfloat16)
    basis = (mx.random.normal((16, columns), key=k2) * 0.3).astype(mx.float32)
    mx.eval(rel, basis)
    return rel, basis


def same_bits(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool(
        mx.array_equal(mx.contiguous(a).view(mx.uint16), mx.contiguous(b).view(mx.uint16)).item())


def attempt(rows: int, asked: str) -> dict:
    rel, basis = operands(rows, COLUMNS, seed=7 * rows + 3)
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
        "tile": list(nax_profile.simd_tile()[0] or ()),
        "gate": list(nax_profile.profile_form()),
        "fallback": {key: value for key, value in counts.items() if key.startswith("fallback.nax_profile")},
        "library_bits_served": same_bits(got, want),
        "verdicts": {repr(key): value for key, value in nax_profile._VERDICT.items()},
    }


def timing(rows: int, calls: int = 40) -> dict:
    """Our launch and the library's product, same operands, alternating, per call."""

    rel, basis = operands(rows, COLUMNS, seed=11 * rows + 5)
    basis_bf16 = nax_profile._bf16_basis(basis)
    tile = nax_profile.simd_tile()[0]
    ours = lambda: nax_profile._launch_simd(rel, basis_bf16, tile)  # noqa: E731
    stock = lambda: rel @ basis.astype(rel.dtype)  # noqa: E731
    out = {}
    for name, call in (("ours", ours), ("library", stock)):
        mx.eval(call())
        best = None
        for _ in range(3):
            started = time.perf_counter()
            for _ in range(calls):
                mx.eval(call())
            best = min(best or 1e9, (time.perf_counter() - started) / calls)
        out[name] = best
    out["ours_over_library"] = out["ours"] / out["library"] if out["library"] else None
    out["calls"] = calls
    out["rows"] = rows
    return out


def main() -> int:
    info = mx.device_info(mx.gpu)
    out = {
        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "device_info": info,
        "gpu_generation": gpu_generation(),
        "policy": gpu_policy.current_policy().describe(),
        "lane_source": nax_profile.__file__,
        "candidate_source_present": nax_profile._SOURCE_SIMD is not None,
        "tile": list(nax_profile.simd_tile()[0] or ()),
        "cases": [attempt(rows, asked) for rows in ROWS for asked in ("", "simd")],
    }
    proved = [case for case in out["cases"] if any(v for k, v in case["verdicts"].items() if "simd" in k)]
    if proved:
        os.environ[nax_profile.CANDIDATE_ENV] = "simd"
        out["timing"] = [timing(rows) for rows in ROWS]
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
