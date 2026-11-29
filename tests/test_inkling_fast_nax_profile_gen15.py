"""The generation-15 candidate for the RC6 profile lane: a copy of the library's form, and its proof.

Item 4 of docs/plans/m3-ultra-96gb.md. The lane is written and refused on an M3 Ultra
(``fallback.nax_profile.no_matrix_units``, 31,008 counted declines in the measured reference arm on
the optimized-speed pack at 16k, ``ultra-run1/inkling-m3ultra-reference-ref-optimized-speed-16k``)
because it is built on the installed MLX's matrix-unit fragments and a generation-15 Mac does not have
them. The candidate (``nax_profile._SOURCE_SIMD``) is the library's *other* form - its
``GEMMKernel`` staged tile loop, its ``BlockLoader`` staging and its ``BlockMMA`` 8x8 float32
fragments, all read from the installed package - launched on tiles the installed library itself uses
(``nax_profile.SIMD_TILES``), with only the library's choice of tiles left to us, and the bit proof
left to the machine that has to answer it.

What these tests pin:

* the candidate runs, and gives the product: on every shape the lane uses, within the rounding a
  bfloat16 store has - a launch that is merely *close* to a matrix product is not a candidate;
* the tiles are the installed library's: asking for another one is refused by name, counted, and the
  library's product serves;
* the basis is cast to the stream's type once, by the library's own cast, not re-rounded per call;
* the proof decides, per shape and per tile: a candidate that does not match the library's bits is
  declined and never approximated, and the caller gets the library's bits either way;
* a matrix-unit GPU keeps its proven launch whatever is asked for, and an unasked generation-15 Mac
  sees nothing new.
"""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

needs = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal GPU")


def nax_profile():
    from mtplx.models.inkling.fast import nax_profile as module

    return module


def _bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(
        mx.array_equal(mx.contiguous(a).view(mx.uint16), mx.contiguous(b).view(mx.uint16)).item())


def _operands(rows=16, heads=24, k=16, columns=1024, seed=5):
    k1, k2 = mx.random.split(mx.random.key(seed))
    rel = (mx.random.normal((1, rows, heads, k), key=k1) * 3).astype(mx.bfloat16)
    basis = (mx.random.normal((k, columns), key=k2) * 0.3).astype(mx.float32)
    mx.eval(rel, basis)
    return rel, basis


def _stock(rel, basis):
    return rel @ basis.astype(rel.dtype)


@pytest.fixture(autouse=True)
def _clean_verdicts(monkeypatch):
    from collections import OrderedDict

    monkeypatch.setattr(nax_profile(), "_VERDICT", {})
    monkeypatch.setattr(nax_profile(), "_BASIS", OrderedDict())
    yield


@needs
@pytest.mark.parametrize("rows,columns", [(1, 1024), (24, 1024), (32, 1024), (33, 1024), (576, 1024),
                                          (4095, 1024), (64, 2048)])
def test_the_candidate_gives_the_product_on_the_library_tiles(rows, columns):
    """Every tile the installed library uses for a bfloat16 nn product, every shape the lane uses.

    Compared against a float32 product: the candidate accumulates in float32 and rounds once, so what
    must hold is the product itself, to within the bfloat16 store. Not bit equality - that question
    belongs to the machine whose library runs this form.
    """

    module = nax_profile()
    rel, basis = _operands(rows=rows, columns=columns, seed=rows + columns)
    flat = mx.reshape(mx.contiguous(rel), (-1, 16))
    basis_bf16 = module._bf16_basis(basis)
    ref = flat.astype(mx.float32) @ basis.astype(mx.float32)
    for tile in module.SIMD_TILES:
        if columns % tile[1]:
            continue
        got = module._launch_simd(flat, basis_bf16, tile)
        mx.eval(got, ref)
        g = mx.reshape(got, (-1, columns)).astype(mx.float32)
        assert mx.all(g == g).item(), (tile, rows, columns)  # no NaN: nothing read out of place
        scale = mx.max(mx.abs(ref)).item()
        err = (mx.max(mx.abs(g - ref)) / scale).item()
        assert err < 1e-2, (tile, rows, columns, err)


@needs
def test_the_basis_is_cast_once_and_by_the_librarys_own_cast():
    """The candidate's staged tiles read bfloat16, so the basis is cast once and kept bit-for-bit."""

    module = nax_profile()
    _, basis = _operands(rows=4)
    first = module._bf16_basis(basis)
    again = module._bf16_basis(basis)
    assert first is again
    assert first.dtype == mx.bfloat16
    assert _bits(first, mx.contiguous(basis).astype(mx.bfloat16))
    assert module._bf16_basis(first) is first, "a bfloat16 basis is passed through, not recast"


@needs
def test_the_tiles_are_the_installed_librarys_and_another_is_refused(monkeypatch):
    from mtplx.models.inkling.fast.routes import capture_counts

    monkeypatch.delenv(nax_profile().SIMD_TILE_ENV, raising=False)
    assert nax_profile().simd_tile() == (nax_profile().SIMD_TILES[0], "")
    assert nax_profile().simd_tile()[0] in nax_profile().SIMD_TILES

    monkeypatch.setenv(nax_profile().SIMD_TILE_ENV, "64,64,16,2,2")
    assert nax_profile().simd_tile() == ((64, 64, 16, 2, 2), "")

    monkeypatch.setenv(nax_profile().SIMD_TILE_ENV, "48,48,16,2,2")
    form, why = nax_profile().simd_tile()
    assert form is None and why.startswith("bad_simd_tile"), why

    monkeypatch.setattr(nax_profile(), "gpu_generation", lambda: 15)
    monkeypatch.setenv(nax_profile().CANDIDATE_ENV, "simd")
    rel, basis = _operands(rows=8)
    want = _stock(rel, basis)
    with capture_counts() as counts:
        got = nax_profile().profile(rel, basis, lambda: want)
    assert _bits(got, want)
    assert any(key.startswith("fallback.nax_profile.bad_simd_tile") for key in counts), dict(counts)
    assert not nax_profile()._VERDICT, "a refused tile is not a judgement about the bits"


@needs
def test_a_tile_wider_than_the_profile_is_refused(monkeypatch):
    """BN must divide the profile's columns; a 1,024-column profile and a 64-column tile is fine, a
    48-column tile would read past the row."""

    monkeypatch.setattr(nax_profile(), "SIMD_TILES", ((48, 48, 16, 2, 2),))
    monkeypatch.setattr(nax_profile(), "gpu_generation", lambda: 15)
    monkeypatch.setenv(nax_profile().CANDIDATE_ENV, "simd")
    rel, basis = _operands(rows=8)
    want = _stock(rel, basis)
    from mtplx.models.inkling.fast.routes import capture_counts

    with capture_counts() as counts:
        got = nax_profile().profile(rel, basis, lambda: want)
    assert _bits(got, want)
    assert any("does_not_divide" in key for key in counts), dict(counts)
    assert not nax_profile()._VERDICT


@needs
@pytest.mark.parametrize("rows", [1, 8, 16, 17, 32, 33, 64])
def test_the_proof_decides_and_the_caller_gets_the_library_bits(monkeypatch, rows):
    """Whichever way the proof lands on this Mac, the caller gets the library's bits.

    On a matrix-unit Mac the library's product is the NAX form for the wide shapes and its simdgroup
    form for some narrow ones, so the candidate proves on some panels here and is declined on others.
    Neither outcome is the point: a declined candidate must hand the library's launch back rather than
    an approximation of its own, and a judgement is recorded once per shape and tile.
    """

    from mtplx.models.inkling.fast.routes import capture_counts

    monkeypatch.setenv(nax_profile().CANDIDATE_ENV, "simd")
    monkeypatch.setattr(nax_profile(), "gpu_generation", lambda: 15)
    rel, basis = _operands(rows=rows)
    want = _stock(rel, basis)
    with capture_counts() as counts:
        got = nax_profile().profile(rel, basis, lambda: want)
    assert got.shape == want.shape and got.dtype == want.dtype
    assert _bits(got, want), dict(counts)
    judged = {key: verdict for key, verdict in nax_profile()._VERDICT.items() if str(key[4]).startswith("simd")}
    assert len(judged) == 1, judged
    if not all(judged.values()):
        assert counts.get("fallback.nax_profile.differs", 0) >= 1, dict(counts)
        with capture_counts() as again:
            assert _bits(nax_profile().profile(rel, basis, lambda: want), want)
        assert again.get("fallback.nax_profile.differs", 0) >= 1, dict(again)


@needs
def test_a_matrix_unit_gpu_keeps_its_proven_launch(monkeypatch):
    monkeypatch.setattr(nax_profile(), "gpu_generation", lambda: 17)
    for asked in ("", "simd", "nax", "anything"):
        monkeypatch.setenv(nax_profile().CANDIDATE_ENV, asked)
        assert nax_profile().profile_form() == ("nax", ""), asked


@needs
def test_an_unasked_generation_15_mac_sees_nothing_new(monkeypatch):
    from mtplx.models.inkling.fast.routes import capture_counts

    monkeypatch.delenv(nax_profile().CANDIDATE_ENV, raising=False)
    monkeypatch.setattr(nax_profile(), "gpu_generation", lambda: 15)
    rel, basis = _operands()
    want = _stock(rel, basis)
    with capture_counts() as counts:
        got = nax_profile().profile(rel, basis, lambda: want)
    assert _bits(got, want)
    assert counts.get("fallback.nax_profile.no_matrix_units", 0) >= 1, dict(counts)
    assert nax_profile().profile_form() == (None, "no_matrix_units")
    assert not nax_profile()._VERDICT, "nothing was asked, so nothing was judged"


@needs
def test_a_gate_refusal_never_builds_a_kernel(monkeypatch):
    """An unasked generation-15 Mac does not compile the candidate: the refusal is the whole act."""

    monkeypatch.delenv(nax_profile().CANDIDATE_ENV, raising=False)
    monkeypatch.setattr(nax_profile(), "gpu_generation", lambda: 15)
    built = []
    from mtplx.models.inkling import launch_limits

    monkeypatch.setattr(launch_limits, "kernel", lambda **kwargs: built.append(kwargs["name"]))
    rel, basis = _operands(rows=4)
    nax_profile().profile(rel, basis, lambda: _stock(rel, basis))
    assert built == [], built
