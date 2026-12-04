"""Module with functions to construct information dataclass for the output's files."""

from .result import (
    AtomicEnvironmentInfo,
    EventSearchOutput,
    ErrorInfo,
    Result,
    ReferenceEventSearchInfo,
    ErrorType,
    ReferenceValidEventsInfo,
    RefinementsInfo,
    EventRefinementOutput,
    EventsInfo,
)
from .psr import PSRError
from typing import TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from .kmc import KMC
import pandas as pd


def info_atomic_environments(
    kmc: "KMC",
    new_environments: list[str],
) -> AtomicEnvironmentInfo:
    """Construct the dataclass containing information of the atomic environments.

    Parameters
    ----------
    kmc : KMC
        the kmc object.
    new_environments : list[str]
        list of new atomic environments at the current step.

    Returns
    -------
    AtomicEnvironmentInfo
        the dataclass containing information of the atomic environments.

    """
    atomic_environments_info = AtomicEnvironmentInfo(
        total_atomic_environments_encounter=len(kmc.visited_environments),
        n_current_atomic_environments=len(
            set(kmc.atomic_environment.atomic_environment_list)
        ),
        n_new_atomic_environments=len(new_environments),
    )
    if kmc.config.control.verbosity == 2:
        atom_group = {}
        for index, item in enumerate(kmc.atomic_environment.atomic_environment_list):
            if item != "crystal":
                if item not in atom_group:
                    atom_group[item] = []
                atom_group[item].append(index)
        atomic_environments_info.atoms_grouped_by_environment = list(
            atom_group.values()
        )
    return atomic_environments_info


def info_reference_event_searches(
    results_reference_event_searches: list[Result[EventSearchOutput, ErrorInfo]],
) -> ReferenceEventSearchInfo:
    """Construct the dataclass containing informations on the reference event searches.

    Parameters
    ----------
    results_reference_event_searches : list[Result[EventSearchOutput, ErrorInfo]]
        list of results of the reference event searches procedure.

    Returns
    -------
    ReferenceEventSearchInfo
        the dataclass containing information on the reference event searches.

    """
    total_event_searches = len(results_reference_event_searches)
    n_success = 0
    n_fails = {"no_event_found": 0, "minima_not_matching_positions": 0}
    for res in results_reference_event_searches:
        if res.is_ok():
            n_success += 1
        else:
            # n_fails += 1
            if res.err_value().type == ErrorType.EVENT_NOT_FOUND:
                n_fails["no_event_found"] += 1
            else:
                n_fails["minima_not_matching_positions"] += 1
    return ReferenceEventSearchInfo(total_event_searches, n_success, n_fails)


def info_is_valid_reference_events(
    results_is_valid_events: list[Result[pd.DataFrame, ErrorInfo]],
) -> ReferenceValidEventsInfo:
    """Construct the dataclass containing informations on whether or not an event has been added to the reference table.

    Parameters
    ----------
    results_is_valid_events : list[Result[pd.DataFrame, ErrorInfo]]
        list of results of the add event procedure.

    Returns
    -------
    ReferenceValidEventsInfo
        the dataclass containing informations on whether or not an event has been added to the reference table.

    """
    n_valid_events = 0
    invalid_events = {
        "dE > emax_event": 0,
        "dE < emin_event": 0,
        "dE inverse < emin_event": 0,
        "Event asymmetric": 0,
        "Event already in reference table": 0,
    }
    for res in results_is_valid_events:
        if res.is_ok():
            n_valid_events += 1
        else:
            match res.err_value().type:
                case ErrorType.EVENT_ENERGY_HIGHER_THAN_THRESHOLD:
                    invalid_events["dE > emax_event"] += 1
                case ErrorType.EVENT_ENERGY_LOWER_THAN_THRESHOLD:
                    invalid_events["dE < emin_event"] += 1
                case ErrorType.EVENT_BACKWARD_ENERGY_LOWER_THAN_THRESHOLD:
                    invalid_events["dE inverse < emin_event"] += 1
                case ErrorType.EVENT_ASYMMETRIC:
                    invalid_events["Event asymmetric"] += 1
                case ErrorType.EVENT_NOT_NEW:
                    invalid_events["Event already in reference table"] += 1
    return ReferenceValidEventsInfo(n_valid_events, invalid_events)


def info_refinements(
    results_refinements: list[Result[EventRefinementOutput, ErrorType]],
    e_thr: float,
) -> RefinementsInfo:
    """Construct the dataclass containing information on the refinements procedure.

    Every failure is listed with its reference event, central atom and generic
    barrier (and symmetry index once past PSR), so that no failed event goes
    unnoticed. Failure types not handled below are counted under ``other``.

    Parameters
    ----------
    results_refinements : list[Result[EventRefinementOutput, ErrorType]]
        list of results from the refinement procedure.
    e_thr : float
        Refinement threshold (eV) used this step.

    Returns
    -------
    RefinementsInfo
        the dataclass containing information on the refinements procedure.

    """
    n_attempts = len(results_refinements)
    n_successes = 0
    n_generic = 0
    n_psr_fails = 0
    psr_keys = ("no_match_found", "matching_score_>_matching_threshold")
    extra = {
        "matching_score_>_matching_threshold": ["matching_score"],
        "invalid_dE": ["sym", "dE_refined"],
        "invalid_minima": ["sym"],
        "event_not_found": ["sym", "partn_error"],
        "other": ["sym", "error"],
    }
    keys = (*psr_keys, "invalid_dE", "invalid_minima", "event_not_found", "other")
    n_fails = {
        key: {
            "n": 0,
            "ref_event": [],
            "central_atom": [],
            "dE_reference": [],
            **{k: [] for k in extra.get(key, [])},
        }
        for key in keys
    }
    for res in results_refinements:
        if res.is_ok():
            n_successes += 1
            if res.ok_value().refined == "F":
                n_generic += 1
            continue
        err = res.err_value()
        variables = err.variables if isinstance(err.variables, dict) else {}
        match err.type:
            case PSRError.NO_MATCH_FOUND:
                key = "no_match_found"
            case PSRError.MATCHING_SCORE_ABOVE_ACCEPTANCE_THRESHOLD:
                key = "matching_score_>_matching_threshold"
                n_fails[key]["matching_score"].append(variables.get("matching_score"))
            case ErrorType.REFINEMENT_INVALID_ENERGY_BARRIER:
                key = "invalid_dE"
                n_fails[key]["dE_refined"].append(variables.get("dE_refined"))
            case ErrorType.REFINEMENT_INVALID_MINIMA:
                key = "invalid_minima"
            case ErrorType.EVENT_NOT_FOUND:
                key = "event_not_found"
                n_fails[key]["partn_error"].append(_partn_error_text(err.details))
            case _:
                key = "other"
                name = getattr(err.type, "name", str(err.type))
                n_fails[key]["error"].append(f"{name}: {err.message}")
        if key in psr_keys:
            n_psr_fails += 1
        entry = n_fails[key]
        entry["n"] += 1
        entry["ref_event"].append(_as_int(variables.get("n_ref_event")))
        entry["central_atom"].append(_as_int(variables.get("central_atom")))
        entry["dE_reference"].append(variables.get("dE_reference"))
        if "sym" in entry:
            entry["sym"].append(_as_int(variables.get("sym")))

    return RefinementsInfo(
        n_attempts=n_attempts,
        n_sucesses=n_successes,
        n_partn_jobs=n_attempts - n_generic - n_psr_fails,
        n_generic=n_generic,
        e_thr=float(e_thr),
        n_fails=n_fails,
    )


def refinements_summary(info: RefinementsInfo) -> str:
    """One pykmc.log line: how many pARTn refinements succeeded this step."""
    n_partn_ok = info.n_sucesses - info.n_generic
    rate = (
        f"{100 * n_partn_ok / info.n_partn_jobs:.1f}%" if info.n_partn_jobs else "n/a"
    )
    n_psr = (
        info.n_fails["no_match_found"]["n"]
        + info.n_fails["matching_score_>_matching_threshold"]["n"]
    )
    return (
        f"\t :=> Refinement summary: {n_partn_ok}/{info.n_partn_jobs} pARTn "
        f"refinements succeeded ({rate}), {n_psr} PSR rejections, {info.n_generic} "
        f"events above e_thr = {info.e_thr:.4f} eV kept the generic barrier"
    )


def _as_int(value):
    """Plain int (or None) so that the YAML output stays readable."""
    return None if value is None else int(value)


def _partn_error_text(details) -> str:
    """Text of the pARTn error of the last refinement attempt.

    ``partn_refine`` stores ``artn.get_error()`` = ``(code, message)``. Code 0 means
    pARTn reported no error: the attempts failed on ``r_delr_sad_thr``.
    """
    if isinstance(details, (tuple, list)) and len(details) == 2:
        code, msg = details
        if int(code) == 0:
            return "0: no pARTn error (delr_sad >= r_delr_sad_thr)"
        return f"{int(code)}: {str(msg).strip()}"
    return str(details)


def info_active_events(system_types, reference_table, active_table) -> EventsInfo:
    """Construct dataclass with active events information"""

    # active table data
    central_atom = active_table.table["atom_index"].to_numpy(dtype=int, copy=True)
    types = np.array(system_types)[central_atom]
    reference_events = active_table.table["num_reference_event"].to_numpy(copy=True)
    dE_forward = active_table.table["energy_barrier"].to_numpy(copy=True)
    k = active_table.table["k"].to_numpy(copy=True)
    refined = active_table.table["refined"].to_numpy(copy=True)

    # Needed mapping to access reference table info
    idx_ref = reference_table.table["idx_ref"].values
    mapping_event_id = dict(zip(idx_ref, reference_table.table["event_id"].values))
    mapping_dra = dict(zip(idx_ref, reference_table.table["dra"].values))
    mapping_backward = dict(zip(idx_ref, reference_table.table["idx_backward"].values))
    mapping_energy = dict(zip(idx_ref, reference_table.table["energy_barrier"].values))

    # get info applying mapping
    # Defensive: KMC.run evicts active rows whose reference event was purged, so
    # every key should be present. A missing one only blanks its own log line.
    initial_topologies = np.array(
        [mapping_event_id.get(ref) for ref in reference_events]
    )
    dra_i = np.array([mapping_dra.get(ref, np.nan) for ref in reference_events])
    backward_events = np.array(
        [mapping_backward.get(ref, -1) for ref in reference_events]
    )
    dE_backward = np.array([mapping_energy.get(ref, np.nan) for ref in backward_events])
    dra_f = np.array([mapping_dra.get(ref, np.nan) for ref in backward_events])

    dE_asym = np.abs(dE_forward - dE_backward)

    return EventsInfo(
        types=types,
        central_atom=central_atom,
        initial_topologies=initial_topologies,
        reference_events=reference_events,
        dE_forward=dE_forward,
        dE_backward=dE_backward,
        dE_asym=dE_asym,
        k=k,
        dra_i=dra_i,
        dra_f=dra_f,
        refined=refined,
    )


def info_basin_events(
    system_types, reference_table, connectivity_table, exit_state
) -> EventsInfo:
    """Construct dataclass with exit basin events"""

    # Only exit state
    data = connectivity_table.df[
        connectivity_table.df["transient"] == False
    ].reset_index(drop=True)
    idx_selected_event = data.index[data["state_connexion"] == exit_state][0]

    # Connectivity table data
    central_atom = data["central_atom"].to_numpy(dtype=int, copy=True)
    types = np.array(system_types)[central_atom]
    reference_events = data["event_connexion"].to_numpy(copy=True)
    dE_forward = data["dE_forward"].to_numpy(copy=True)
    k = data["k_forward"].to_numpy(copy=True)
    refined = len(central_atom) * ["T"]

    # Needed mapping to extract reference table info
    idx_ref = reference_table.table["idx_ref"].values
    mapping_dra = dict(zip(idx_ref, reference_table.table["dra"].values))
    mapping_backward = dict(zip(idx_ref, reference_table.table["idx_backward"].values))
    mapping_energy = dict(zip(idx_ref, reference_table.table["energy_barrier"].values))

    # Apply mapping
    dra_i = np.array([mapping_dra[ref] for ref in reference_events])
    backward_events = np.array([mapping_backward[ref] for ref in reference_events])
    dE_backward = np.array([mapping_energy[ref] for ref in backward_events])
    dra_f = np.array([mapping_dra[ref] for ref in backward_events])

    dE_asym = np.abs(dE_forward - dE_backward)

    return idx_selected_event, EventsInfo(
        types=types,
        central_atom=central_atom,
        initial_topologies=None,
        reference_events=reference_events,
        dE_forward=dE_forward,
        dE_backward=dE_backward,
        dE_asym=dE_asym,
        k=k,
        dra_i=dra_i,
        dra_f=dra_f,
        refined=refined,
    )
