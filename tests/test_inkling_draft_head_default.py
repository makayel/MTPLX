"""The draft-only quantized vocabulary head now has a machine default (item 13 of the Ultra plan).

Before, `MTPLX_INKLING_DRAFT_HEAD_BITS` unset meant off everywhere, and the lane stayed off because
it costs memory - which is a 32 GB argument applied to a 96 GB machine. Measured on an M3 Ultra
96 GB (studio01, 2026-11-28): the 8-bit head took a warm 4,096-token prompt at a 128-token answer
from 44 tok/s mean (21-74 across five runs) to 70 mean / 86 max, and with the per-round depth
controller to 74 mean / 88 max, at the same peak memory and the same draft acceptance.

The default is therefore keyed on the memory of the machine this build measured, and nothing else:
the switch still wins in both directions (`off` turns it back off on a 128 GB Mac), a machine below
the measured threshold keeps today's behaviour, and the reason a process resolved to what it
resolved to is a question any reader can ask.
"""

from __future__ import annotations

import pytest

from mtplx.models.inkling import draft


@pytest.fixture(autouse=True)
def _fresh_decision(monkeypatch):
    draft.reset_draft_head_decision()
    yield
    draft.reset_draft_head_decision()


def _memory(monkeypatch, gib: float) -> None:
    import mtplx.hardware as hardware

    monkeypatch.setattr(hardware, "total_memory_gib", lambda: gib)


@pytest.mark.parametrize(
    ("raw", "memory_gib", "expected_bits", "expected_source"),
    [
        ("8", 32.0, 8, "env"),
        ("6", 32.0, 6, "env"),
        ("4", 96.0, 4, "env"),
        ("off", 128.0, None, "off"),
        ("0", 128.0, None, "off"),
        ("", 96.0, draft.DRAFT_HEAD_DEFAULT_BITS, "memory default"),
        ("", 128.0, draft.DRAFT_HEAD_DEFAULT_BITS, "memory default"),
        ("", 95.9, None, "memory below the measured default"),
        ("", 32.0, None, "memory below the measured default"),
    ],
)
def test_the_switch_wins_and_the_machine_decides_when_there_is_no_switch(monkeypatch, raw, memory_gib, expected_bits, expected_source):
    _memory(monkeypatch, memory_gib)
    if raw:
        monkeypatch.setenv(draft.DRAFT_HEAD_BITS_ENV, raw)
    else:
        monkeypatch.delenv(draft.DRAFT_HEAD_BITS_ENV, raising=False)
    assert draft.draft_head_bits() == expected_bits
    assert draft.draft_head_bits_source() == expected_source


def test_the_decision_is_resolved_once_and_a_reconfiguration_can_re_read_it(monkeypatch):
    _memory(monkeypatch, 96.0)
    monkeypatch.delenv(draft.DRAFT_HEAD_BITS_ENV, raising=False)
    assert draft.draft_head_bits() == 8
    _memory(monkeypatch, 16.0)  # the machine does not change; the cache proves it was read once
    assert draft.draft_head_bits() == 8
    draft.reset_draft_head_decision()
    assert draft.draft_head_bits() is None
    assert draft.draft_head_bits_source() == "memory below the measured default"


@pytest.mark.parametrize("raw", ["9", "abc", "off-ish", "3"])
def test_an_impossible_switch_is_refused_loudly(monkeypatch, raw):
    _memory(monkeypatch, 96.0)
    monkeypatch.setenv(draft.DRAFT_HEAD_BITS_ENV, raw)
    with pytest.raises(ValueError) as error:
        draft.draft_head_bits()
    assert draft.DRAFT_HEAD_BITS_ENV in str(error.value)


def test_quantize_draft_head_follows_the_resolved_default(monkeypatch):
    import mlx.core as mx

    _memory(monkeypatch, 96.0)
    monkeypatch.delenv(draft.DRAFT_HEAD_BITS_ENV, raising=False)
    weight = mx.random.normal((256, 128)).astype(mx.bfloat16)
    quantized = draft.quantize_draft_head(weight, group_size=64)
    assert quantized is not None, "the 96 GB default did not reach the head builder"
    assert getattr(quantized, "bits", None) == draft.DRAFT_HEAD_DEFAULT_BITS

    _memory(monkeypatch, 32.0)
    draft.reset_draft_head_decision()
    assert draft.quantize_draft_head(weight, group_size=64) is None
