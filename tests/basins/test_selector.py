import numpy as np
import pandas as pd
import pydantic
import pytest

import pykmc.basins.selection as selection
from pykmc.basins import FPTASelector
from pykmc.basins.connectivity import StatesConnectivity
from pykmc.config import BasinConfig
from pykmc.result import ErrorType


class TestSelector:
    def test_ftpa(self, test_logger, connectivity_table_Cu):

        test_logger.debug("FTPA selector for Copper fake")
        # Get fake connectivity table (Cu 1 sia 1 vac, remove transition sia event)
        connectivity_table = connectivity_table_Cu

        selector = FPTASelector()
        result = selector.select_from_connectivity(connectivity_table)

        test_logger.debug(
            "For connectivity table : \n {}".format(connectivity_table.df)
        )
        test_logger.debug(
            "FTPASelector build Generator matrix : \n {}".format(selector.M_abs)
        )
        test_logger.debug("And reduced matrix : \n {}".format(selector.M_abs_reduced))
        test_logger.debug(
            "Got exit time = {} and exit state = {}".format(
                result.ok_value().t_exit, result.ok_value().exit_state
            )
        )


def _two_state_chain():
    """Transient 0, 1; exits 2 (A), 3 (B). Rates (ps^-1): 0->A 1, 0->1 1, 1->0 0.01,
    1->B 0.01. Exact exit probabilities from 0: P(A) = 2/3, P(B) = 1/3."""
    conn = StatesConnectivity()
    df = pd.DataFrame(
        [(0, 2, 1.0), (0, 1, 1.0), (1, 0, 0.01), (1, 3, 0.01)],
        columns=["state", "state_connexion", "k_forward"],
    )
    df["transient"] = df["state_connexion"].isin(df["state"])
    conn.df = df
    return conn


def _draw(selector, n, seed):
    np.random.seed(seed)
    conn = _two_state_chain()
    out = [selector.select_from_connectivity(conn).ok_value() for _ in range(n)]
    return np.array([o.exit_state for o in out]), np.array([o.t_exit for o in out])


class TestExitStateRule:
    def test_flux_rule_gives_the_exact_exit_probabilities(self):
        states, _ = _draw(FPTASelector(exit_state_rule="flux"), 4000, 0)
        assert abs(np.mean(states == 2) - 2 / 3) < 0.03  # 4 sigma for 4000 draws
        # The absorbed-probability rule is biased towards A on this chain (about
        # 0.89), so the check above can tell the two rules apart.
        states, _ = _draw(FPTASelector(exit_state_rule="absorbed"), 4000, 0)
        assert np.mean(states == 2) - 2 / 3 > 0.15

    def test_default_rule_is_absorbed_and_unchanged(self):
        assert FPTASelector().exit_state_rule == "absorbed"
        assert BasinConfig().exit_state_rule == "absorbed"
        default = _draw(FPTASelector(), 200, 1)
        explicit = _draw(FPTASelector(exit_state_rule="absorbed"), 200, 1)
        flux = _draw(FPTASelector(exit_state_rule="flux"), 200, 1)
        assert np.array_equal(default[0], explicit[0])
        assert np.array_equal(default[1], explicit[1])
        # Both rules use the same random numbers: the exit times do not change.
        assert np.array_equal(default[1], flux[1])

    def test_unknown_rule_is_rejected(self):
        with pytest.raises(ValueError):
            FPTASelector(exit_state_rule="mean")
        with pytest.raises(pydantic.ValidationError):
            BasinConfig(exit_state_rule="mean")

    def test_no_positive_weight_returns_err(self, monkeypatch):
        monkeypatch.setattr(
            selection, "solve_master_equation", lambda M, t, p0: np.zeros(len(p0))
        )
        result = FPTASelector(exit_state_rule="flux").select_from_connectivity(
            _two_state_chain()
        )
        assert not result.is_ok()
        assert result.err_value().type == ErrorType.BASIN_EXIT_STATE_NOT_FOUND
