"""The Inkling draft vocabulary head stays opt-in, and this file is why.

On 2026-11-28 this build tried to turn it on by itself at 96 GiB and above. The evidence looked
strong: on an M3 Ultra, five runs of a warm 4,096-token prompt went 44 tok/s mean without the head
and 70 mean with it. It was wrong, and the mistake is worth keeping as a test because it is the
repo's own mistake pattern, dressed up as data:

* the control runs happened while the Mac sat at 45-47 C with its GPU read at 338-770 MHz, and the
  head runs happened at 41-44 C - a state difference bigger than the setting being measured;
* the configurations were not paired: every configuration was one server boot, measured once, in
  table order, so "configuration" and "when it ran" were the same variable;
* measured again on a Mac cooled to 34 C, with a fan controller installed and 3,640 RPM verified,
  control and the 8-bit head are the same within their spread - 53.9 / 49.5 / 56.6 against 53.7 /
  49.5 / 49.0 - and the fans-at-max configuration is 57.4 / 56.5 / 55.3.

So the head is opt-in again. It is a real switch worth measuring (item 13 of
docs/plans/m3-ultra-96gb.md) - it is not a default this build has earned, and a machine's memory is
not a receipt. What re-enables it is a paired arm measured on a Mac in the same thermal state, which
the decode ladder can now produce.
"""

from __future__ import annotations

import pytest

from mtplx.models.inkling import draft


@pytest.mark.parametrize("memory_gib", [8.0, 32.0, 96.0, 128.0, 192.0])
def test_memory_alone_never_turns_the_draft_head_on(monkeypatch, memory_gib):
    import mtplx.hardware as hardware

    monkeypatch.setattr(hardware, "total_memory_gib", lambda: memory_gib)
    monkeypatch.delenv(draft.DRAFT_HEAD_BITS_ENV, raising=False)
    assert draft.draft_head_bits() is None, (
        f"a {memory_gib} GiB machine cannot earn a default by its RAM: the head needs a paired "
        "measurement on that machine class (docs/plans/m3-ultra-96gb.md item 13)"
    )


def test_the_switch_still_selects_it_explicitly(monkeypatch):
    import mtplx.hardware as hardware

    monkeypatch.setattr(hardware, "total_memory_gib", lambda: 32.0)
    for bits in (4, 6, 8):
        monkeypatch.setenv(draft.DRAFT_HEAD_BITS_ENV, str(bits))
        assert draft.draft_head_bits() == bits


def test_the_quantizer_follows_the_explicit_switch_only(monkeypatch):
    import mlx.core as mx

    weight = mx.random.normal((256, 128)).astype(mx.bfloat16)

    monkeypatch.delenv(draft.DRAFT_HEAD_BITS_ENV, raising=False)
    assert draft.quantize_draft_head(weight, group_size=64) is None

    monkeypatch.setenv(draft.DRAFT_HEAD_BITS_ENV, "8")
    quantized = draft.quantize_draft_head(weight, group_size=64)
    assert quantized is not None
    assert getattr(quantized, "bits", None) == 8
