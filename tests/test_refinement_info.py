"""Refinement statistics written to pykmc.info (``info_refinements``).

Every failed refinement is listed with its reference event, central atom,
generic barrier and symmetry index (and the pARTn error or the refined barrier
where relevant); the attempts are split into pARTn jobs and events that keep
their generic barrier; the step's refinement threshold is reported.
"""

import numpy as np

from pykmc.info_simulation import info_refinements, refinements_summary
from pykmc.psr import PSRError
from pykmc.result import Err, ErrorInfo, ErrorType, EventRefinementOutput, Ok

E_THR = 0.35


def _ok(refined):
    return Ok(
        EventRefinementOutput(
            central_atom_index=0,
            saddle_positions=np.zeros((1, 3)),
            E_saddle=0.3,
            refined=refined,
        )
    )


def _err(type_, details=None, message="", **variables):
    return Err(
        ErrorInfo(type=type_, message=message, details=details, variables=variables)
    )


def _results():
    return [
        _ok("T"),
        _ok("T"),
        _ok("F"),
        _ok("F"),
        _ok("F"),
        _err(
            PSRError.NO_MATCH_FOUND,
            n_ref_event=7,
            central_atom=11,
            sym=-1,
            dE_reference=0.9,
        ),
        _err(
            PSRError.MATCHING_SCORE_ABOVE_ACCEPTANCE_THRESHOLD,
            n_ref_event=np.int64(8),
            central_atom=12,
            sym=-1,
            dE_reference=1.1,
            matching_score=0.2,
        ),
        _err(
            ErrorType.REFINEMENT_INVALID_ENERGY_BARRIER,
            n_ref_event=3,
            central_atom=13,
            sym=1,
            dE_reference=0.33,
            dE_refined=0.41,
        ),
        _err(
            ErrorType.EVENT_NOT_FOUND,
            details=(-10, " NUMBER OF STEPS EXCEEDS THE LIMIT "),
            n_ref_event=4,
            central_atom=100,
            sym=0,
            dE_reference=0.25,
        ),
        _err(
            ErrorType.EVENT_NOT_FOUND,
            details=(0, ""),
            n_ref_event=2,
            central_atom=14,
            sym=2,
            dE_reference=0.26,
        ),
        _err(
            ErrorType.REFINEMENT_INVALID_MINIMA,
            n_ref_event=5,
            central_atom=15,
            sym=0,
            dE_reference=0.3,
        ),
        _err(
            ErrorType.EVENT_NOT_NEW,
            message="unexpected",
            n_ref_event=6,
            central_atom=16,
            sym=1,
            dE_reference=0.31,
        ),
    ]


def test_counts():
    info = info_refinements(_results(), E_THR)
    assert info.n_attempts == 12
    assert info.n_sucesses == 5
    assert info.n_generic == 3
    # 2 successful pARTn jobs + invalid_dE + 2 event_not_found + invalid_minima
    # + other; the 2 PSR rejections never reach pARTn
    assert info.n_partn_jobs == 7
    assert info.e_thr == E_THR
    assert {k: v["n"] for k, v in info.n_fails.items()} == {
        "no_match_found": 1,
        "matching_score_>_matching_threshold": 1,
        "invalid_dE": 1,
        "invalid_minima": 1,
        "event_not_found": 2,
        "other": 1,
    }


def test_failed_events_are_listed():
    f = info_refinements(_results(), E_THR).n_fails
    nm = f["no_match_found"]
    assert (nm["ref_event"], nm["central_atom"]) == ([7], [11])
    assert nm["dE_reference"] == [0.9]
    assert "sym" not in nm

    ms = f["matching_score_>_matching_threshold"]
    assert ms["ref_event"] == [8] and type(ms["ref_event"][0]) is int
    assert (ms["central_atom"], ms["dE_reference"]) == ([12], [1.1])
    assert ms["matching_score"] == [0.2]

    de = f["invalid_dE"]
    assert (de["ref_event"], de["central_atom"], de["sym"]) == ([3], [13], [1])
    assert (de["dE_refined"], de["dE_reference"]) == ([0.41], [0.33])

    nf = f["event_not_found"]
    assert nf["ref_event"] == [4, 2]
    assert nf["central_atom"] == [100, 14]
    assert nf["sym"] == [0, 2]
    assert nf["dE_reference"] == [0.25, 0.26]
    assert nf["partn_error"] == [
        "-10: NUMBER OF STEPS EXCEEDS THE LIMIT",
        "0: no pARTn error (delr_sad >= r_delr_sad_thr)",
    ]

    im = f["invalid_minima"]
    assert (im["ref_event"], im["central_atom"], im["sym"]) == ([5], [15], [0])

    other = f["other"]
    assert (other["ref_event"], other["central_atom"]) == ([6], [16])
    assert other["sym"] == [1]
    assert other["error"] == ["EVENT_NOT_NEW: unexpected"]


def test_no_failures():
    info = info_refinements([_ok("T"), _ok("F")], E_THR)
    assert (info.n_attempts, info.n_sucesses, info.n_partn_jobs, info.n_generic) == (
        2,
        2,
        1,
        1,
    )
    assert all(v["n"] == 0 for v in info.n_fails.values())


def test_summary_line():
    line = refinements_summary(info_refinements(_results(), E_THR))
    assert "2/7 pARTn refinements succeeded (28.6%)" in line
    assert "2 PSR rejections" in line
    assert "3 events above e_thr = 0.3500 eV kept the generic barrier" in line
    assert "n/a" in refinements_summary(info_refinements([_ok("F")], E_THR))
