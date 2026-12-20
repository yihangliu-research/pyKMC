"""Regression test for the end-of-step ordering in ``KMC.run``.

The step-output log reads the executed event's row from the active table
(``active_table.table.loc[idx_selected_event]``). Pruning the table for
recycling must therefore happen AFTER that read: with no recycler attached
(``recycle = False``, the default) ``prune_for_recycling`` clears the whole
table, and with a recycler attached the executed row is always dropped, so a
prune placed before the log raises ``KeyError`` on the first executed step.

The test drives one real ``KMC.run`` step with the engine-, search- and
refinement-stages stubbed out, and asserts the step line was written from the
still-live row and that the prune still ran afterwards.

After refinement, the step must also be logged if the active table starts
empty or every reconstruction fails.
"""

from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

import pykmc.kmc as kmc_module
from pykmc.kmc import KMC
from pykmc.result import Err, ErrorInfo, ErrorType, EventRefinementOutput, Ok

from .conftest import make_rate_constant


class _FakeManager:
    """Engine-pool stand-in exposing the calls ``KMC.run`` makes."""

    def initialize_sessions(self, config: Any, system: Any) -> None:
        """Pretend to boot the session pool."""

    def use_local(self) -> None:
        """Pretend to switch engines to local mode."""

    def use_global(self) -> None:
        """Pretend to switch engines to global mode."""

    def set_all_positions(self, positions: Optional[np.ndarray] = None) -> None:
        """Pretend to broadcast positions to the engines."""

    def broadcast(self, *args: Any, **kwargs: Any) -> None:
        """Pretend to broadcast a call to the engines."""

    def shutdown(self) -> None:
        """Pretend to shut the pool down."""


class _RecordingLoggers:
    """No-op logger that records the step-output line arguments.

    ``KMC.run`` evaluates ``active_table.table.loc[idx_selected_event]``
    while building the arguments for ``table_line_info_kmc`` — the exact
    expression that raises ``KeyError`` if the table was pruned too early —
    so recording the received values proves the row was still live.
    """

    def __init__(self) -> None:
        self.step_lines: list[dict[str, Any]] = []
        self.info_blocks: list[str] = []
        self.summaries: list[str] = []

    def info(self, name: str, msg: Any = "", *args: Any, **kwargs: Any) -> None:
        """Record pykmc.info blocks, swallow other info messages."""
        if name == "info":
            self.info_blocks.append(msg)
        if name == "log" and "Refinements accepted:" in msg:
            self.summaries.append(msg)

    def error(self, *args: Any, **kwargs: Any) -> None:
        """Swallow error messages."""

    def events_file_step_first_line(self, *args: Any, **kwargs: Any) -> None:
        """Swallow events-file header lines."""

    def events_applicable_info_line(self, *args: Any, **kwargs: Any) -> None:
        """Swallow events-file applicable-event lines."""

    def events_basin_info_line(self, *args: Any, **kwargs: Any) -> None:
        """Swallow events-file basin lines."""

    def table_line_info_kmc(
        self,
        name: str,
        step: int,
        delta_t: float,
        total_time: float,
        total_energy: Any,
        energy_barrier: Any,
        num_reference_event: Any,
        k_event: Any,
        k_tot: Any,
        disp_max: float,
        disp_tot: float,
        n_moved: int,
        step_wall_time: float,
    ) -> None:
        """Record the step line exactly as ``KMC.run`` evaluated it."""
        self.step_lines.append(
            {
                "step": step,
                "num_reference_event": num_reference_event,
                "energy_barrier": energy_barrier,
                "k": k_event,
            }
        )


class _FakeEventSearch:
    """Event-search output with no successful searches."""

    results: list[Any] = []

    def get_successes_results(self) -> list[Any]:
        """No new generic events this step."""
        return []


class _FakeRefinement:
    """Return the same candidates to the logger and the active table."""

    def __init__(
        self, outputs: list[EventRefinementOutput], *, failures: tuple = ()
    ) -> None:
        self._outputs = outputs
        self.results = [Ok(event) for event in outputs] + list(failures)
        self.n_partn_jobs = len(self.results)
        self.e_thr = 0.1

    def get_successes_results(self) -> list[EventRefinementOutput]:
        """Return the canned refined events."""
        return self._outputs


@pytest.fixture
def sim(
    config_Cu,
    system_Cu,
    reference_table_Cu_fake,
    visited_environments_Cu,
    monkeypatch,
    tmp_path,
):
    """One real KMC step with controlled search and refinement results."""
    monkeypatch.chdir(tmp_path)
    config_Cu.control.n_steps = 1
    config_Cu.control.basin = False
    config_Cu.control.recycle = False

    sim = KMC(config_Cu)
    sim.system = system_Cu
    sim.manager = _FakeManager()
    sim.loggers = _RecordingLoggers()
    sim.rate_constant = make_rate_constant(config_Cu)
    sim.reference_table = reference_table_Cu_fake
    sim.visited_environments = visited_environments_Cu
    # The fake table predates the idx_ref and k_pref columns add_events reads.
    reference = sim.reference_table.table
    reference["idx_ref"] = reference.index
    reference["k_pref"] = config_Cu.rateconstant.k0

    monkeypatch.setattr(sim, "minimize_system", lambda: None)
    monkeypatch.setattr(sim, "execute_event_searches", lambda atoms: _FakeEventSearch())
    monkeypatch.setattr(sim, "add_reference_events", lambda results: [])
    sim.execute_refinements = Mock()
    monkeypatch.setattr(sim, "_save", lambda: None)
    monkeypatch.setattr(sim, "_append_snapshot_to_trajectory", lambda: None)
    monkeypatch.setattr(sim, "_save_restart_file", lambda *args: None)
    return sim


def _refined_event(sim, atom):
    return EventRefinementOutput(
        central_atom_index=atom,
        saddle_positions=sim.system.positions.copy(),
        E_saddle=1.0,
        min2_positions=sim.system.positions.copy(),
        dE_forward=0.5,
        num_reference_event=int(sim.reference_table.table.index[0]),
        refined="T",
    )


def test_step_log_reads_executed_row_before_prune(sim, monkeypatch):
    """One executed step must log the event's row, then prune the table."""
    refined_event = _refined_event(sim, 0)
    sim.execute_refinements.return_value = _FakeRefinement([refined_event])
    reconstruction_output = SimpleNamespace(
        min2_positions=sim.system.positions.copy(), min2_etot=-1.0
    )
    monkeypatch.setattr(
        sim,
        "reconstruction",
        lambda table: (Ok(reconstruction_output), 1.0, 1.0, 0, [], []),
    )
    monkeypatch.setattr(
        kmc_module,
        "info_active_events",
        lambda *args, **kwargs: SimpleNamespace(
            output_msg=lambda selected: (selected, "")
        ),
    )

    with pytest.raises(SystemExit):
        sim.run()

    # The step line was written from the still-live executed row.
    assert len(sim.loggers.step_lines) == 1
    line = sim.loggers.step_lines[0]
    assert line["num_reference_event"] == refined_event.num_reference_event
    assert line["energy_barrier"] == pytest.approx(0.5)
    (block,) = sim.loggers.info_blocks
    stats = yaml.safe_load(block)["refinements_info"]
    assert stats["n_partn_jobs"] == stats["n_sucesses"] == 1
    assert "failures" not in stats
    assert "e_thr" not in stats
    (summary,) = sim.loggers.summaries
    assert summary.endswith("e_thr = 0.100000 eV")

    # The prune still ran after the log: with no recycler attached the
    # persistent active table is cleared for the next step.
    assert len(sim.active_table.table) == 0


def test_empty_reference_table_stops_before_refinement(sim):
    """An empty reference table stops the step before any refinement output."""
    sim.reference_table.table = sim.reference_table.table.iloc[:0].copy()
    with pytest.raises(SystemExit):
        sim.run()

    sim.execute_refinements.assert_not_called()
    assert sim.loggers.summaries == []
    assert sim.loggers.info_blocks == []
    assert sim.loggers.step_lines == []


def test_step_info_written_when_no_event_can_be_executed(sim):
    """The last step's pykmc.info block, with its failures, is written before exit."""
    failure = Err(
        ErrorInfo(
            type=ErrorType.EVENT_NOT_FOUND,
            message="no event found",
            variables={
                "n_ref_event": 3,
                "central_atom": 4,
                "sym": 0,
                "partn_code": 0,
                "partn_message": "",
            },
        )
    )
    sim.execute_refinements.return_value = _FakeRefinement([], failures=(failure,))

    with pytest.raises(SystemExit):
        sim.run()

    (block,) = sim.loggers.info_blocks
    info = yaml.safe_load(block)
    assert info["step"] == 1
    assert "e_thr" not in info["refinements_info"]
    (summary,) = sim.loggers.summaries
    assert "Refinements accepted: 0/1" in summary
    assert summary.endswith("e_thr = 0.100000 eV")
    assert info["refinements_info"]["failures"] == [
        {
            "type": "EVENT_NOT_FOUND",
            "ref_event": 3,
            "central_atom": 4,
            "sym": 0,
            "partn_code": 0,
        }
    ]
    assert sim.loggers.step_lines == []


def test_step_info_written_after_all_reconstructions_fail(sim, monkeypatch):
    """Reconstruction failures must not erase or reclassify successful refinements."""
    events = [_refined_event(sim, atom) for atom in (0, 1)]
    sim.execute_refinements.return_value = _FakeRefinement(events)
    attempted = []

    def reject(idx, active_table):
        attempted.append(active_table.table.loc[idx, "atom_index"])
        return Err(
            ErrorInfo(type=ErrorType.RECONSTRUCTION_INVALID_MIN1, message="bad minimum")
        )

    monkeypatch.setattr(sim, "_reconstruction_active_event", reject)
    with pytest.raises(SystemExit):
        sim.run()

    assert sorted(attempted) == [0, 1]
    assert sim.active_table.table.empty
    (block,) = sim.loggers.info_blocks
    info = yaml.safe_load(block)
    assert info["step"] == 1
    stats = info["refinements_info"]
    assert stats["n_partn_jobs"] == stats["n_sucesses"] == 2
    assert "failures" not in stats
    (summary,) = sim.loggers.summaries
    assert "Refinements accepted: 2/2" in summary
    assert sim.loggers.step_lines == []
