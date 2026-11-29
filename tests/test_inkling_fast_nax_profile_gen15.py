"""The generation-15 candidate for the RC6 profile lane: what it may try, and what it may never do.

Item 4 of docs/plans/m3-ultra-96gb.md. The lane is written and refused on an M3 Ultra
(``fallback.nax_profile.no_matrix_units``, 31,008 counted declines in the measured reference arm on
the optimized-speed pack at 16k, ``ultra-run1/inkling-m3ultra-reference-ref-optimized-speed-16k``)
because it is built on the installed MLX's matrix-unit fragments and a generation-15 Mac does not have
them. The candidate switch (``MTPLX_INKLING_NAX_PROFILE_CANDIDATE=simd``) exists so that a Mac without
matrix units can be offered a launch of the library's *other* form, judged by the same first-use,
per-shape, bit-for-bit proof as everything else in that module.

The candidate has no source yet (``nax_profile._SOURCE_SIMD is None``): the two shapes tried were
guesses about the library's fragment layout rather than copies of it, and a guess run on a machine
that cannot judge it teaches nothing. What those attempts found is written down there. So these tests
pin the discipline:

* an unasked Mac sees nothing new - the gate, the counter name and the library's bits are unchanged;
* an asked Mac is refused by name when there is no candidate to run, counted, and the library's
  product serves;
* when a candidate does exist, the caller still gets the library's bits whichever way the proof
  lands - a candidate that cannot prove itself is declined, never approximated;
* a matrix-unit GPU keeps its proven launch: asking for a candidate does not demote it;
* a candidate that fails to build or fails the bit proof is declined, and the library's product serves;
* a candidate launch is cached by its source text, so one candidate is never quietly used for another.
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
    monkeypatch.setattr(nax_profile(), "_VERDICT", {})
    yield


@needs
def test_the_candidate_has_no_source_yet(monkeypatch):
    """Stated, so the refusal below is read as what it is and not as a hardware answer."""

    assert nax_profile()._SOURCE_SIMD is None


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
def test_an_asked_generation_15_mac_is_refused_by_name(monkeypatch):
    """No candidate source: the refusal says so, it does not pretend to have tested one."""

    from mtplx.models.inkling.fast.routes import capture_counts

    monkeypatch.setenv(nax_profile().CANDIDATE_ENV, "simd")
    monkeypatch.setattr(nax_profile(), "gpu_generation", lambda: 15)
    assert nax_profile().profile_form() == (None, "no_candidate_source")
    rel, basis = _operands()
    want = _stock(rel, basis)
    with capture_counts() as counts:
        got = nax_profile().profile(rel, basis, lambda: want)
    assert _bits(got, want)
    assert counts.get("fallback.nax_profile.no_candidate_source", 0) >= 1, dict(counts)
    assert not counts.get("fallback.nax_profile.no_matrix_units"), dict(counts)
    assert not nax_profile()._VERDICT, "a refusal is not a judgement about the bits"


@needs
def test_a_matrix_unit_gpu_keeps_its_proven_launch(monkeypatch):
    monkeypatch.setattr(nax_profile(), "gpu_generation", lambda: 17)
    for asked in ("", "simd", "nax"):
        monkeypatch.setenv(nax_profile().CANDIDATE_ENV, asked)
        assert nax_profile().profile_form() == ("nax", ""), asked


@needs
@pytest.mark.parametrize("rows", [1, 8, 16, 17, 32, 33, 64])
def test_a_candidate_that_cannot_prove_itself_is_declined_not_approximated(monkeypatch, rows):
    """The mechanism, without putting a made-up kernel on the GPU.

    The switch's promise is that the caller gets the library's bits either way. A candidate that fails
    to build, and a candidate judged False by the bit proof, must both end the same way: counted,
    declined, library launch. Building a deliberately wrong launch to see that would put a launch
    nobody asked for in front of a Metal driver, which is not what this test is for.
    """

    from mtplx.models.inkling.fast.routes import capture_counts

    monkeypatch.setenv(nax_profile().CANDIDATE_ENV, "simd")
    monkeypatch.setattr(nax_profile(), "gpu_generation", lambda: 15)
    monkeypatch.setattr(nax_profile(), "_SOURCE_SIMD", "    // a candidate under development\n")
    rel, basis = _operands(rows=rows)
    want = _stock(rel, basis)

    def boom(rel, basis):
        raise RuntimeError("the candidate does not build yet")

    monkeypatch.setattr(nax_profile(), "_launch_simd", boom)
    with capture_counts() as counts:
        got = nax_profile().profile(rel, basis, lambda: want)
    assert got.shape == want.shape and got.dtype == want.dtype
    assert _bits(got, want), dict(counts)
    judged = {key: verdict for key, verdict in nax_profile()._VERDICT.items() if key[-1] == "simd"}
    assert judged and not any(judged.values()), judged
    assert counts.get("fallback.nax_profile.differs", 0) >= 1, dict(counts)

    # A candidate already judged on this shape: no second attempt, still the library's bits.
    with capture_counts() as again:
        got = nax_profile().profile(rel, basis, lambda: want)
    assert _bits(got, want)
    assert again.get("fallback.nax_profile.differs", 0) >= 1, dict(again)


@needs
def test_a_candidate_launch_is_cached_by_its_source(monkeypatch):
    """Two candidates are two launches.

    A launch cached by nothing but its name is cached for the process: the first one built would serve
    every later arm, whichever candidate asked - a launch quietly reused across a decision it was never
    judged on. The source text is the key, so this test records the builder calls rather than compiling
    made-up kernels.
    """

    from mtplx.models.inkling import launch_limits

    calls = []

    def record(**kwargs):
        calls.append(kwargs["source"])
        return f"built:{kwargs['source']}"

    monkeypatch.setattr(launch_limits, "kernel", record)
    assert nax_profile()._kernel_simd("a") == "built:a"
    assert nax_profile()._kernel_simd("b") == "built:b"
    assert nax_profile()._kernel_simd("a") == "built:a"
    assert calls == ["a", "b"], calls
    with pytest.raises(RuntimeError, match="no source yet"):
        nax_profile()._kernel_simd("")
