import numpy as np
from .exit_time_solver import BisectionSolver
from .connectivity import StatesConnectivity
from .utils import solve_master_equation
from pykmc.result import (
    Result,
    Ok,
    Err,
    ErrorInfo,
    ErrorType,
    BasinSelectorOutput,
    BasinExitTimeSolverOutput,
)

# TODO : Use a Abstract Selector (if implement a new one, eg MRT)
# TODO : For the moment spectral decomposition=True is hardcoded, and it is assumed that we use BisectionSolver, need to modify if use different (and use builder)


class FPTASelector:
    """
    Selector implementing First Passage Time Analysis (FPTA) to determine the exit time and absorbing state of a basin.

    This class follows the procedure described in Ref. [1, 2]:

        1. Build the full generator matrix.
        2. Construct a reduced generator matrix where all absorbing states are collapsed into a single effective absorbing state.
        3. Use a numerical solver to compute the exit time from the reduced system.
        4. Given the exit time, compute the probability distribution over the original absorbing states and select the exit state.

    Step 4 follows ``exit_state_rule``:

        - ``"absorbed"`` (default): weight of exit state j = probability already absorbed in j at t_exit, p_j(t_exit) [2].
        - ``"flux"``: weight of exit state j = flux into j at t_exit, sum_i p_i(t_exit) k_ij over the transient states i [1].
          Given the exit time, this is the exit law of the absorbing Markov chain.

    Attributes
    ----------
    M_abs : np.ndarray or None
        Full absorbing generator matrix (transient + absorbing states).
    M_abs_reduced : np.ndarray or None
        Reduced matrix where all absorbing states are merged into a single one.
    exit_state_rule : str
        ``"absorbed"`` or ``"flux"`` (see step 4).

    References
    ----------
    [1] doi.org/10.1063/1.3369627
    [2] doi.org/10.1063/5.0015039
    """

    def __init__(self, exit_state_rule: str = "absorbed") -> None:

        if exit_state_rule not in ("absorbed", "flux"):
            raise ValueError(
                f"exit_state_rule must be 'absorbed' or 'flux', got {exit_state_rule!r}"
            )
        self.M_abs = None  # Absorbing Markov chain generator matrix
        self.M_abs_reduced = None  # Reduced absorbing markoc chain generator matrix
        self.exit_state_rule = exit_state_rule

    def select_from_connectivity(
        self, connectivity_table: StatesConnectivity
    ) -> Result[BasinSelectorOutput, ErrorInfo]:
        """
        Find both an exit time and an exit absorbing state from a `StatesConnectivity` object.

        Parameters
        ----------
        connectivity_table : StatesConnectivity
            StatesConnectivity object.

        Returns
        -------
        Result[BasinSelectorOutput, ErrorInfo]
            - Ok(BasinSelectorOutput(t_exit, exit_state) ) on success.
            - Err(ErrorInfo) if exit time solver failed, or if no exit state has a
              positive weight at t_exit.
        """

        # Number of transient states
        n_transient_states = len(set(connectivity_table.df["state"]))

        # Build generator matrix
        self.build_absorbing_matrix_from_connectivity(connectivity_table)
        # Build reduced matrix (all absorbing states as one)
        self.build_reduced_matrix(n_transient_states)

        # Find exit time :
        result = self.get_exit_time()
        if not result.is_ok():  # Solver Err when determining t_exit
            return result
        t_exit = result.ok_value().t_exit

        # Find exit state
        exit_state = self.select_absorbing_state(t_exit=t_exit)
        if exit_state is None:
            return Err(
                ErrorInfo(
                    type=ErrorType.BASIN_EXIT_STATE_NOT_FOUND,
                    message=(
                        "Basin: no exit state has a positive weight at t_exit = {} "
                        "(exit_state_rule = {})".format(t_exit, self.exit_state_rule)
                    ),
                )
            )

        return Ok(BasinSelectorOutput(t_exit=t_exit, exit_state=exit_state))

    def build_absorbing_matrix_from_connectivity(
        self, connectivity_table: StatesConnectivity
    ) -> None:
        """
        Construct the full generator matrix M_abs from a `StatesConnectivity` object.

        The matrix is defined as:
            - M_ij = -k_ji for i ≠ j
            - M_ii = -sum_{j≠i} M_ij
        where k are the rates.

        We force the absorbing -> transient rate to be equal to 0.

        Parameters
        ----------
        connectivity_table : StatesConnectivity
            StatesConnectivity object with forward/backward rates.

        Returns
        -------

        None
        """

        # Build empty Absorbin markoc chain transition matrix
        n_states = (
            max(
                set(connectivity_table.df["state"])
                | set(connectivity_table.df["state_connexion"])
            )
            + 1
        )
        self.M_abs = np.zeros((n_states, n_states))

        # Non diagonal elements : M_ij = -k_ji
        for _, row in connectivity_table.df.iterrows():
            # for each row we find
            i = row["state"]
            j = row["state_connexion"]

            self.M_abs[j, i] -= row["k_forward"]
        # Absorbing columns will always be O since we initialize M as a Null matrix and absorbing state are never in ['state']

        # Diagonal elements : M_ii = sum_j k_ij
        for i in range(
            len(set(connectivity_table.df["state"]))
        ):  # only diag for transient states
            # since M_ij has kj->i elements
            self.M_abs[i, i] = -sum(
                [self.M_abs[j, i] for j in range(n_states) if j != i]
            )

    def build_reduced_matrix(self, n_transient_states: int) -> None:
        """
        Build the reduced generator matrix where all absorbing states are collapsed into a single absorbing state.

        Parameters
        ----------
        n_transient_states : int
            Number of transient states.

        Returns
        -------
        None

        Notes
        -----
        Reducing the absorbing block reduces the matrix size and accelerates computation of exp(-M_abs * t).
        """

        self.M_abs_reduced = np.zeros((n_transient_states + 1, n_transient_states + 1))
        # Copy the transient part
        self.M_abs_reduced[:n_transient_states, :n_transient_states] = self.M_abs[
            :n_transient_states, :n_transient_states
        ]

        ## Sum the rates of absorbing states only line is affected, last row should be = 0
        for i in range(n_transient_states):
            self.M_abs_reduced[-1, i] = self.M_abs[n_transient_states:, i].sum()

    def get_exit_time(self) -> Result[BasinExitTimeSolverOutput, ErrorInfo]:
        """
        Use Solver to find the exit time form the reduced matrix.

        Returns
        -------
        Result[BasinExitTimeSolverOutput, ErrorInfo]
            - Ok(result) containing t_exit on success.
            - Err(ErrorInfo) if solver failed.
        """

        # Initialize
        p0 = np.zeros(len(self.M_abs_reduced))
        p0[0] = 1  # we are always in state 0 when entering the basin

        # Pick random number between [0,1) representing the probability of being in an absorbing states after time t
        r1 = np.random.random()

        # Use solver :
        exit_time_solver = BisectionSolver(self.M_abs_reduced, p0, r1)
        result = exit_time_solver.solve()

        return result

    def select_absorbing_state(self, t_exit: float) -> int | None:
        """
        Find which absorbing state is reached at the given exit time.

        Parameters
        ----------
        t_exit : float
            Exit time.

        Returns
        -------
        int or None
            Index of the absorbing state selected (matching the original
            numbering of the full matrix M_abs), or None if no absorbing state
            has a positive weight.
        """

        # Compute full probability vector
        # initial vector
        p0 = np.zeros(len(self.M_abs))
        p0[0] = 1  # always at state 0 when entering the basin

        # compute P = ext(-Mt)p0
        p = solve_master_equation(self.M_abs, t_exit, p0)

        n_transient = len(self.M_abs_reduced) - 1
        if self.exit_state_rule == "flux":
            # Flux into each absorbing state j at t_exit: sum_i p_i k_ij, with
            # M_abs[j, i] = -k_ij. Clip round-off negatives of the small p_i.
            p_transient = np.clip(p[:n_transient], 0.0, None)
            weights = -self.M_abs[n_transient:, :n_transient] @ p_transient
        else:
            # Probability already absorbed in each absorbing state
            weights = p[n_transient:]
        total = np.sum(weights)
        if not (np.isfinite(total) and total > 0.0):
            return None
        # asjust so sum gives 1
        p_absorbing = weights / total

        # choose exit state
        p_absorbing_cumul = np.cumsum(p_absorbing)
        r2 = np.random.random()
        state_exit = np.searchsorted(p_absorbing_cumul, r2)

        return state_exit + n_transient
