"""The relative-position profile of a visit, ``rel @ rel_basis``, as our launch (lane F1).

RC6 multiplies each visit's relative queries ``rel`` ``(1, W, 24, 16)`` bf16 by the layer's basis
``(16, 1024)`` with one library product on the matrix units: 48 launches a one-token step, each a
single remainder step of the library's tile loop (K = 16, padded to its 32), accumulated in float32
and stored as bf16. This launch issues the same two matrix-unit multiplies per 16 rows and 32
columns (the installed MLX's own fragment layout and multiply-accumulate, ``steel/gemm/nax.h``,
read from the installed package when the launch is built, ``library_gemm.library``), with the same
zero padding and the same float32-to-bf16 store, so its outputs carry the library's bits; one
simdgroup per (16-row block, 32-column tile).

Class A, decided per shape on this Mac on the first call against the library product, bit for bit;
a float16 stream (the FP16 siblings), another K or a shape that differs keeps the library's launch,
counted ``fallback.nax_profile.<why>``. A GPU without matrix units (Apple GPU generation below 17:
M1 to M4, and the M3 Ultra) keeps it too, before anything is built
(``fallback.nax_profile.no_matrix_units``): the library's product there is its simdgroup-matrix form,
which the launch above does not reproduce.
``MTPLX_INKLING_NAX_PROFILE=0`` turns it off.

The second form below (``_SOURCE_SIMD``) is the attempt at that library form. It is only tried when an
operator asks for it (``MTPLX_INKLING_NAX_PROFILE_CANDIDATE=simd``), it is judged the same way as
everything else here - bit for bit on this Mac, first call, per shape, per form - and a mismatch counts
``fallback.nax_profile.differs`` and leaves the library's product in place. It is not a default on any
machine until a generation-15 Mac has proved it, and that proof is what the candidate switch exists to
produce. It has no source yet: the gate refuses it by name (``fallback.nax_profile.no_candidate_source``)
instead of running a guess, and what the first two attempts found about the installed library is written
down where the source will go.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import mlx.core as mx
from .. import launch_limits

from .library_gemm import gpu_generation
from .routes import count

#: (rows, K, columns, basis dtype, form) -> True when the launch gives the library's bits on this Mac.
_VERDICT: dict = {}
SIMDGROUPS = 8

#: Which form to attempt on a Mac whose generation does not earn one by itself.
CANDIDATE_ENV = "MTPLX_INKLING_NAX_PROFILE_CANDIDATE"

_SOURCE = """
    using Frag = mlx::steel::BaseNAXFrag;
    typedef Frag::dtype_frag_t<float> acc_t;
    typedef Frag::dtype_frag_t<bfloat16_t> in_t;
    constexpr uint RB = (M + 15) / 16;       // 16-row blocks of rel
    constexpr uint TILES = N / 32;           // 32-column tiles of the profile
    const uint item = threadgroup_position_in_grid.x * NSG + simdgroup_index_in_threadgroup;
    if (item >= RB * TILES) return;
    const uint rb = item / TILES, tile = item % TILES;
    acc_t lo = acc_t(0.0f), hi = acc_t(0.0f);
    // K padded to the library's 32: two multiplies of 16 (the second over zeros when K = 16).
    for (uint kk = 0; kk < 2; ++kk) {
        in_t a, b0, b1;
        for (short i = 0; i < 8; ++i) {
            const short2 at = Frag::get_coord(i);
            const uint m = rb * 16 + uint(at.y), k = kk * 16 + uint(at.x);
            a[i] = (m < M && k < K) ? rel[m * K + k] : bfloat16_t(0.0f);
            const uint kr = kk * 16 + uint(at.y), col = tile * 32 + uint(at.x);
            b0[i] = kr < K ? static_cast<bfloat16_t>(basis[kr * N + col]) : bfloat16_t(0.0f);
            b1[i] = kr < K ? static_cast<bfloat16_t>(basis[kr * N + col + 16]) : bfloat16_t(0.0f);
        }
        Frag::mma(lo, hi, a, metal::bool_constant<false>{}, b0, b1, metal::bool_constant<false>{});
    }
    for (short i = 0; i < 8; ++i) {
        const short2 at = Frag::get_coord(i);
        const uint m = rb * 16 + uint(at.y);
        if (m < M) {
            const uint o = m * N + tile * 32 + uint(at.x);
            out[o] = static_cast<bfloat16_t>(lo[i]);
            out[o + 16] = static_cast<bfloat16_t>(hi[i]);
        }
    }
"""


#: The generation-15 candidate's source, or None when there is no candidate worth running. What the
#: first two attempts found, so the next one starts from the installed library and not from the same
#: guesses:
#:
#: 1. ``metal::simdgroup_matrix<T, rows, cols>`` is not the plain Metal API inside an MLX kernel. MLX's
#:    ``utils.h`` puts its own ``simdgroup_matrix`` in the ``metal::`` namespace and its static_assert
#:    admits 8x8 only - which is why ``steel::BaseMMAFrag`` asserts "Only 8 x 8 fragment matrices are
#:    currently supported". A 32x32 tile here is a 4x4 array of 8x8 fragments; a 32x16 operand matrix
#:    does not exist.
#: 2. That array is ``steel::MMATile``, and ``BlockMMA`` (steel/gemm/mma.h) is the library's own use of
#:    it, which is the shape to copy: fragments in the ACCUMULATOR type (float32) with the bfloat16
#:    operands cast in while loading; ``for kk in 0..BK step 8`` over the K axis; ``tile_matmad(Ctile,
#:    Atile, Btile, Ctile)`` accumulating in place with N serpentine; the operands staged through
#:    threadgroup memory by ``BlockLoader``; and each simdgroup's pointer already carrying its lane's
#:    coordinate, from ``BaseMMAFrag::get_coord(thread_index_in_simdgroup)`` - each lane holds 2 elements
#:    of an 8x8 frag at fm = (qid&4) + ((lane/2)%4), fn = (qid&2)*2 + (lane%2)*2, qid = lane/4. The frag
#:    offsets are then (i*8)*w_x rows by (j*8)*w_y columns where w_x, w_y are the simdgroups' arrangement
#:    in the threadgroup tile (WM, WN), not 1 and 1, and the bounds ``load_safe`` checks are frag offsets,
#:    not the lane's own row.
#:
#: Copying that answers the question the plan asks - does the library's own form, launched by us without
#: its dispatch, beat the library's launch on this part? - instead of a different one: does some
#: arithmetic of ours happen to agree with the library's? Writing it needs a generation-15 Mac in front
#: of the work, because that is the only machine whose verdict means anything here.
_SOURCE_SIMD = None


def enabled():
    return os.environ.get("MTPLX_INKLING_NAX_PROFILE", "1").strip().lower() not in ("0", "off", "false", "no")


def candidate_form() -> str:
    """The form the operator has asked for: ``nax`` or ``simd``, or ``""`` when nothing was asked.

    Anything else in the variable counts as nothing asked. A matrix-unit GPU is not asked: it keeps the
    launch it has already proved.
    """

    raw = os.environ.get(CANDIDATE_ENV, "").strip().lower()
    return raw if raw in ("nax", "simd") else ""


def profile_form() -> tuple[Optional[str], str]:
    """``(form, why)``: what this Mac may run, before anything is compiled.

    A generation-17-and-up GPU gets the matrix-unit launch, as always. Below that, nothing is
    attempted unless the candidate switch names a form: an unasked generation-15 Mac keeps the
    library's product and the ``no_matrix_units`` count, exactly as before this candidate existed.
    """

    generation = gpu_generation()
    if generation >= 17:
        return "nax", ""
    asked = candidate_form()
    if asked == "simd" and _SOURCE_SIMD is not None:
        # simdgroup_matrix exists from the first Apple Silicon GPUs; the question is never whether the
        # hardware can issue it, only whether our launch gives the library's bits with it.
        if 13 <= generation < 17:
            return "simd", ""
        return None, f"no readable GPU generation ({generation})"
    if asked == "simd":
        return None, "no_candidate_source"
    return None, "no_matrix_units"


@lru_cache(maxsize=1)
def _library():
    # The installed MLX's matrix-unit fragment and multiply (steel/gemm/nax.h, with the tile loop
    # that includes it): library_gemm's reader, shared with the exact read.
    from .library_gemm import library

    return library("matrix_units")


@lru_cache(maxsize=1)
def _kernel():
    text, _why = _library()
    return launch_limits.kernel(name="mtplx_inkling_nax_profile", input_names=["rel", "basis"],
                                output_names=["out"], source=_SOURCE,
                                header=text + "\nusing namespace mlx::steel;\n")


@lru_cache(maxsize=8)
def _kernel_simd(source: str):
    """The candidate launch, cached by its source text.

    The source is the cache key on purpose. A kernel cached by nothing but its name is cached for the
    whole process: the first candidate built would serve every later one, whichever machine asked and
    whichever candidate it named - a launch silently reused across a decision it was never judged on.
    """

    if not source:
        raise RuntimeError("mtplx inkling nax_profile: the generation-15 candidate has no source yet")
    return launch_limits.kernel(name="mtplx_inkling_profile_simd", input_names=["rel", "basis"],
                                output_names=["out"], source=source, header="")


def _launch_simd(rel, basis):
    """The same product through a candidate launch of the library's other form: 32 rows by 32 columns
    per simdgroup, the K axis in order, accumulated in float32 and stored as bf16.

    The geometry the candidate has to fill; it is reached only when ``profile_form`` has accepted a
    source for it.
    """

    k, n = basis.shape
    rows = rel.size // k
    items = -(-rows // 32) * (n // 32)
    return _kernel_simd(_SOURCE_SIMD or "")(
        inputs=[rel, basis],
        template=[("M", rows), ("K", k), ("N", n), ("NSG", SIMDGROUPS)],
        grid=(-(-items // SIMDGROUPS) * SIMDGROUPS * 32, 1, 1),
        threadgroup=(SIMDGROUPS * 32, 1, 1),
        output_shapes=[(*rel.shape[:-1], n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(
        mx.array_equal(mx.contiguous(a).view(mx.uint16), mx.contiguous(b).view(mx.uint16)).item())


def _launch(rel, basis):
    k, n = basis.shape
    rows = rel.size // k
    items = -(-rows // 16) * (n // 32)
    return _kernel()(
        inputs=[rel, basis],
        template=[("M", rows), ("K", k), ("N", n), ("NSG", SIMDGROUPS)],
        grid=(-(-items // SIMDGROUPS) * SIMDGROUPS * 32, 1, 1),
        threadgroup=(SIMDGROUPS * 32, 1, 1),
        output_shapes=[(*rel.shape[:-1], n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def profile(rel, basis, stock):
    """``rel @ basis.astype(rel.dtype)`` (bf16) in our launch where proven, else ``stock()``."""
    if not enabled():
        return stock()
    why = None
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        why = "device"
    elif rel.dtype != mx.bfloat16 or basis.dtype not in (mx.bfloat16, mx.float32):
        why = "dtype"
    elif basis.ndim != 2 or rel.shape[-1] != basis.shape[0] or basis.shape[0] > 32 or basis.shape[1] % 32:
        why = "shape"
    else:
        form, gate_why = profile_form()
        if form is None:
            why = gate_why
        elif form == "nax" and _library()[0] is None:
            why = "library_text"
    if why is not None:
        count(f"fallback.nax_profile.{why}")
        return stock()
    launch = _launch if form == "nax" else _launch_simd
    key = (rel.size // basis.shape[0], basis.shape[0], basis.shape[1], str(basis.dtype), form)
    verdict = _VERDICT.get(key)
    if verdict is None:
        try:
            got, want = launch(rel, basis), stock()
            mx.eval(got, want)
            verdict = _same(got, want)
        except (RuntimeError, ValueError):
            verdict = False
        _VERDICT[key] = verdict
        from .attn_input import count_route

        count_route(("proved:" if verdict else "refused:") + "nax_profile_" + "_".join(map(str, key)))
    if not verdict:
        count("fallback.nax_profile.differs")
        return stock()
    return launch(rel, basis)


__all__ = ["candidate_form", "enabled", "profile", "profile_form"]
