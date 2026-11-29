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

The second form below (``_SOURCE_SIMD``) is a copy of that library form: its ``GEMMKernel`` staged
tile loop, its ``BlockLoader`` staging and its ``BlockMMA`` 8x8 float32 fragments, read from the
installed package (``library_gemm.library("simd_form")``), on tiles the installed library itself uses
for this product (``SIMD_TILES``, the ``gemm`` forms its ``mlx.metallib`` names for bfloat16 nn). Only
the library's *choice* of tiles is left to us, and the switch offers it:
``MTPLX_INKLING_NAX_PROFILE_CANDIDATE=simd`` asks a Mac without matrix units to run the copy, and
``MTPLX_INKLING_NAX_PROFILE_SIMD_TILE=BM,BN,BK,WM,WN`` picks which of its tiles. It is judged the same
way as everything else here - bit for bit on this Mac, first call, per shape, per tile - and a mismatch
counts ``fallback.nax_profile.differs`` and leaves the library's product in place. It is not a default
anywhere: a generation-15 Mac has proved all six of its tiles (docs/plans/m3-ultra-96gb.md 5.11), which
is what makes the served A/B worth running, and a matrix-unit GPU keeps the launch it proved there.
"""

from __future__ import annotations

import os
from collections import OrderedDict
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


#: The generation-15 candidate. What the first two attempts found, kept because it is what the copy
 #: below is built on:
#:
#: 1. ``metal::simdgroup_matrix<T, rows, cols>`` is not the plain Metal API inside an MLX kernel. MLX's
#:    ``utils.h`` puts its own ``simdgroup_matrix`` in the ``metal::`` namespace and its static_assert
#:    admits 8x8 only - which is why ``steel::BaseMMAFrag`` asserts "Only 8 x 8 fragment matrices are
#:    currently supported". A 32x32 tile here is a 4x4 array of 8x8 fragments; a 32x16 operand matrix
#:    does not exist.
#: 2. That array is ``steel::MMATile``, and ``BlockMMA`` (steel/gemm/mma.h) is the library's own use of
#:    it: fragments in the ACCUMULATOR type (float32) with the bfloat16 operands cast in while loading,
#:    ``for kk in 0..BK step 8`` over the K axis, ``tile_matmad(Ctile, Atile, Btile, Ctile)`` accumulating
#:    in place with N serpentine, the operands staged through threadgroup memory by ``BlockLoader``, and
#:    each simdgroup's pointer already carrying its lane's coordinate from
#:    ``BaseMMAFrag::get_coord(thread_index_in_simdgroup)`` - each lane holds 2 elements of an 8x8 frag
#:    at fm = (qid&4) + ((lane/2)%4), fn = (qid&2)*2 + (lane%2)*2, qid = lane/4. The frag offsets are
#:    (i*8)*w_x rows by (j*8)*w_y columns with w_x, w_y the simdgroups' arrangement in the threadgroup
#:    tile (WM, WN), not 1 and 1, and the bounds ``load_safe`` checks are frag offsets, not the lane's own
#:    row. A launch that reaches for those tiles directly therefore has to bring the staging with it -
#:    which is what ``GEMMKernel`` is, and the reason the candidate below is a copy of ``GEMMKernel``
#:    rather than of ``BlockMMA``.
_SOURCE_SIMD = """
    // A copy of the installed library's dense product for a Mac without matrix units: GEMMKernel's
    // staged tile loop (steel/gemm/gemm.h, read from the installed package - library_gemm.library), its
    // BlockLoader deciding which simdgroup stages which slice of the operands, and its BlockMMA
    // accumulating 8x8 simdgroup fragments held in float32, the K axis stepped in blocks of 8, N
    // serpentine, stored back through bfloat16 once. The alignment dispatch is the library's too: a
    // full tile takes the unbounded loads and store, a short one takes the safe ones.
    //
    // What is NOT copied is the library's choice of tiles for a shape. BM, BN, BK, WM and WN arrive as
    // template arguments (simd_tile, below) and the first-use bit proof on a generation-15 Mac says
    // which of the library's own choices this launch matches - which is the whole question item 4 asks.
    using kernel_t = mlx::steel::GEMMKernel<
        bfloat16_t, bfloat16_t, BM, BN, BK, WM, WN, false, false, false, (K % BK == 0), float,
        mlx::steel::TransformNone<bfloat16_t, float>>;

    const uint3 tid = threadgroup_position_in_grid;
    const uint tiles_m = (M + BM - 1) / BM;
    const uint tiles_n = N / BN;                        // the gate keeps N a multiple of BN
    if (tid.y >= tiles_m || tid.x >= tiles_n) return;

    threadgroup bfloat16_t As[kernel_t::tgp_mem_size_a];
    threadgroup bfloat16_t Bs[kernel_t::tgp_mem_size_b];
    threadgroup_barrier(mem_flags::mem_none);

    const size_t c_row = size_t(tid.y) * BM;
    const size_t c_col = size_t(tid.x) * BN;
    const device bfloat16_t* A = rel + c_row * K;
    const device bfloat16_t* B = basis + c_col;
    device bfloat16_t* D = out + c_row * N + c_col;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    thread typename kernel_t::loader_a_t loader_a(A, K, As, sg, lane);
    thread typename kernel_t::loader_b_t loader_b(B, N, Bs, sg, lane);
    thread typename kernel_t::mma_t mma_op(sg, lane);

    const short tgp_bm = short(metal::min(BM, M - int(c_row)));
    const short tgp_bn = short(BN);
    const int iterations = K / BK;
    const short leftover = short(K - iterations * BK);

    if (tgp_bm == BM) {
        kernel_t::template gemm_loop<true, true, (K % BK == 0)>(
            As, Bs, iterations, loader_a, loader_b, mma_op, tgp_bm, tgp_bn, leftover);
        mma_op.store_result(D, N);
    } else {
        kernel_t::template gemm_loop<false, true, (K % BK == 0)>(
            As, Bs, iterations, loader_a, loader_b, mma_op, tgp_bm, tgp_bn, leftover);
        mma_op.store_result_safe(D, N, short2(tgp_bn, tgp_bm));
    }
"""

#: The tiles the installed library itself uses for a bfloat16 nn product: the six ``gemm`` forms its
#: ``mlx.metallib`` names (``steel_gemm_fused_nn_bfloat16_bfloat16_bm*_bn*_bk*_wm*_wn*``). The candidate
#: is only ever one of these, because a launch of the library's form with tiles the library does not
#: have is a new arithmetic question, not the old one asked harder.
SIMD_TILES = ((32, 32, 16, 2, 2), (32, 64, 16, 1, 2), (64, 32, 32, 2, 2),
              (64, 32, 8, 4, 1), (64, 64, 16, 1, 2), (64, 64, 16, 2, 2))
SIMD_TILE_ENV = "MTPLX_INKLING_NAX_PROFILE_SIMD_TILE"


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
    if asked == "simd":
        # simdgroup_matrix exists from the first Apple Silicon GPUs; the question is never whether the
        # hardware can issue it, only whether our launch gives the library's bits with it.
        if 13 <= generation < 17:
            return "simd", ""
        return None, f"no readable GPU generation ({generation})"
    return None, "no_matrix_units"


def simd_tile() -> tuple[Optional[tuple], str]:
    """``(BM, BN, BK, WM, WN)`` for the candidate, and the reason it is refused if it has no tiles.

    The default is the first of the tiles the installed library uses for a bfloat16 nn product. Asking
    for one the installed library does not have is refused (``fallback.nax_profile.bad_simd_tile``):
    such a launch would be a new arithmetic, and its refusal would say something about us, not about
    the machine.
    """

    raw = os.environ.get(SIMD_TILE_ENV, "").strip()
    if not raw:
        return SIMD_TILES[0], ""
    try:
        tile = tuple(int(field) for field in raw.replace(" ", "").split(","))
    except ValueError:
        return None, f"bad_simd_tile ({raw!r} is not BM,BN,BK,WM,WN)"
    if tile not in SIMD_TILES:
        return None, f"bad_simd_tile {tile} (the installed library has {SIMD_TILES})"
    return tile, ""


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
def _simd_library():
    from .library_gemm import library  # noqa: PLC0415

    return library("simd_form")


@lru_cache(maxsize=8)
def _kernel_simd(source: str, header: str):
    """The candidate launch, cached by its source text.

    The source is part of the cache key on purpose. A kernel cached by nothing but its name is cached
    for the whole process: the first candidate built would serve every later one, whichever machine
    asked and whichever candidate it named - a launch silently reused across a decision it was never
    judged on.
    """

    if not source:
        raise RuntimeError("mtplx inkling nax_profile: the generation-15 candidate has no source")
    return launch_limits.kernel(name="mtplx_inkling_profile_simd", input_names=["rel", "basis"],
                                output_names=["out"], source=source,
                                header=header + "\nusing namespace mlx::steel;\n")


#: id(basis) -> (basis held so its id cannot be reused, its bfloat16 copy). The library's product
#: casts the basis to the stream's type every call; the candidate's staged tiles read bfloat16, so it
#: casts once per basis and the cast stops being a launch in the decode loop. The bases are weights -
#: one per layer - so this holds a couple of dozen small arrays; it is bounded anyway, oldest first.
_BASIS: "OrderedDict[int, tuple]" = OrderedDict()
_BASIS_MAX = 64


def _bf16_basis(basis):
    if basis.dtype == mx.bfloat16:
        return basis
    held = _BASIS.get(id(basis))
    if held is not None and held[0] is basis:
        _BASIS.move_to_end(id(basis))
        return held[1]
    copy = mx.contiguous(basis).astype(mx.bfloat16)
    mx.eval(copy)
    _BASIS[id(basis)] = (basis, copy)
    _BASIS.move_to_end(id(basis))
    while len(_BASIS) > _BASIS_MAX:
        _BASIS.popitem(last=False)
    return copy


def _launch_simd(rel, basis, tile=None):
    """The product through the candidate: the library's staged tile loop, on the library's tiles.

    ``basis`` here is already bfloat16 (``_bf16_basis``), as the library's own product receives it.
    """

    k, n = basis.shape
    rows = rel.size // k
    bm, bn, bk, wm, wn = tile or simd_tile()[0]
    threads = wm * wn * 32                               # one threadgroup is one tile of the product
    return _kernel_simd(_SOURCE_SIMD, _simd_library()[0] or "")(
        inputs=[rel, basis],
        template=[("M", rows), ("K", k), ("N", n), ("BM", bm), ("BN", bn),
                  ("BK", bk), ("WM", wm), ("WN", wn)],
        # The grid is in threads: a threadgroup's worth of them per tile, tiles_n across (the columns
        # are a whole multiple of BN, the gate keeps it so) and tiles_m down (the last may be short).
        grid=((n // bn) * threads, -(-rows // bm), 1),
        threadgroup=(threads, 1, 1),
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
        elif (form == "nax" and _library()[0] is None) or (form == "simd" and _simd_library()[0] is None):
            why = "library_text"
        elif form == "simd":
            tile, tile_why = simd_tile()
            if tile is None:
                why = tile_why
            elif basis.shape[1] % tile[1]:
                why = f"simd_tile_columns_{tile[1]}_does_not_divide_{basis.shape[1]}"
        else:
            tile = None
    if why is not None:
        count(f"fallback.nax_profile.{why}")
        return stock()
    if form == "nax":
        launch = _launch
    else:
        def launch(rel, basis, _tile=tile):
            # The candidate's staged tiles read bfloat16, as the library's own product does: the cast
            # happens once per basis here instead of once per call in the decode loop.
            return _launch_simd(rel, _bf16_basis(basis), _tile)
    key = (rel.size // basis.shape[0], basis.shape[0], basis.shape[1], str(basis.dtype), form, tile)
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


__all__ = ["candidate_form", "enabled", "profile", "profile_form", "simd_tile"]
