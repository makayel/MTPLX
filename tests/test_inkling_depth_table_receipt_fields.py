"""The depth table reports the machine it priced and the band it was judged against.

Item 12 of ``docs/plans/m3-ultra-96gb.md``.  The depth controller prices a round table from
this load's own warm-up and refuses a table that does not fit a plausibility band
(``implausible``).  On a machine whose rounds are not the M5's — an M3 Ultra is the case the
plan is about — the band is the most likely thing to refuse a good measurement, and the
fallback is the fixed shape, which is not wrong and not loud.  That is why the check's report
needs the machine and the band in the same document a served session produces: an Ultra's
receipt is written from ``/health``, not from a bench.

These tests pin the shape of that document.  They do not claim any band is right for an
Ultra; item 11 measures it.
"""

from __future__ import annotations

import json

import pytest

mx = pytest.importorskip("mlx.core")

from mtplx.models.inkling.fast import decoder

#: A round table with the shape an M5 load produces: the one-row round, a first proposal
#: inside one to two of it, and each further proposal inside the per-proposal band.
_FITTING_TABLE = (10.0, 12.5, 15.0, 17.5, 20.0)


def test_a_fitting_round_table_is_not_refused():
    assert decoder.implausible(_FITTING_TABLE) is None


@pytest.mark.parametrize(
    ("table", "needle"),
    [
        ((10.0, 8.0, 12.0), "less than the one-row round"),
        ((10.0, 30.0, 34.0), "over 2.0 times the one-row round"),
        ((10.0, 12.0, 18.0), "outside 0.1 to 0.3"),
        ((), "no one-row round"),
    ],
)
def test_a_refused_table_says_which_bound_it_crossed(table, needle):
    reason = decoder.implausible(table)
    assert reason is not None and needle in reason


def test_the_band_a_table_was_judged_with_is_published_beside_the_verdict():
    """Nothing may refuse a table with numbers the health report does not print: an Ultra's
    receipt has to say which band rejected it, or item 11 cannot be read from it."""

    band = decoder.round_cost_band()
    assert band["plausible_first_max"] == decoder.PLAUSIBLE_FIRST_MAX
    assert band["per_proposal_band"] == [decoder.PER_PROPOSAL_BAND[0], decoder.PER_PROPOSAL_BAND[1]]
    assert band["fixed_shape_per_proposal"] == decoder.FIXED_SHAPE_PER_PROPOSAL
    assert band["provenance"]
    json.dumps(band)


def test_the_fixed_shape_the_refusal_falls_back_to_fits_the_band_it_is_refused_by():
    """The fallback is not a second refusal: a table built from the one-row round at the fixed
    fraction passes ``implausible`` on any machine, which is exactly why the decline is quiet."""

    fixed = decoder.fixed_shape(10.0, 5)
    assert fixed[0] == 10.0
    assert decoder.implausible(fixed) is None


def test_the_health_report_names_the_machine_the_table_was_priced_on():
    report = decoder.fast_health()
    machine = report["machine"]
    assert machine["architecture"]
    assert machine["architecture_provenance"] in {"metal", "env"}
    assert isinstance(machine["is_ultra"], bool)
    assert machine["lane_authorizations"] == []
    assert "round_cost_band" in report
    json.dumps(report)


def test_the_depth_table_check_report_carries_the_rounds_and_the_off_counts():
    check = decoder.DepthTableCheck(_FITTING_TABLE)
    for proposals, table_ms in enumerate(_FITTING_TABLE):
        for _ in range(check.MIN_ROUNDS + 10):
            check.observe(proposals, table_ms / 1000.0)
    verdict = check.judge()
    assert verdict["rounds"] == 5 * (check.MIN_ROUNDS + 10)
    assert verdict["off"] == {}
    payload = check.report()
    assert payload["table"] == _FITTING_TABLE
    json.dumps(payload)


def test_a_depth_table_that_disagrees_with_the_rounds_it_priced_is_said():
    """The whole point of the check: a table that does not match the rounds it priced shows up
    in a served session (printed, counted, kept for /health) instead of in a review of receipts
    weeks later.  An Ultra whose rounds miss the M5 band lands here."""

    from mtplx.models.inkling.fast.routes import capture_counts

    check = decoder.DepthTableCheck(_FITTING_TABLE)
    with capture_counts() as counts:
        for proposals in range(len(_FITTING_TABLE)):
            for _ in range(check.MIN_ROUNDS + 10):
                check.observe(proposals, 40.0 / 1000.0)  # every round costs four times the table
        verdict = check.judge()
    assert verdict["off"], verdict
    assert set(verdict["off"]) == set(range(len(_FITTING_TABLE)))
    assert all(row["ratio"] >= 2.0 for row in verdict["off"].values())
    assert counts.get("depth_table.off_by", 0) >= 1, dict(counts)
