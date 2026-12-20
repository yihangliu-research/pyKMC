import pickle
from math import nextafter
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("lammps")

from pykmc.engine import Engine, EngineExtension
from pykmc.engine.lammps import LammpsEngine
from pykmc.result import ErrorType
from .test_engine_contract import EngineContractTests
from dataclasses import dataclass, field


@pytest.fixture(params=["ni_orthorhombic", "ni_triclinic", "ni_slab"])
def system(request):
    return request.getfixturevalue(request.param)


@pytest.fixture(scope="session")
def lammps_config_Ni():
    @dataclass
    class LammpsConfig:
        pair_style: str = "lj/cut 6.0"
        pair_coeff: list[str] = field(default_factory=lambda: ["* * 0.52 2.274"])
        min_style: str = "cg"
        minimize: str = "1e-6 1e-8 1000 10000"
        frz_min: str = "1e-4 1e-6 100 1000"
        verbosity: int = 0

    return LammpsConfig()


@pytest.fixture
def require_serial():
    from mpi4py import MPI

    if MPI.COMM_WORLD.Get_size() > 1:
        pytest.skip("serial tests must run without mpirun")


@pytest.fixture
def refinement_engine(require_serial, monkeypatch):
    plugin = Mock()
    monkeypatch.setattr("pykmc.engine.lammps.pypARTn", plugin)
    return Mock(_is_rank0=True, engine_id=1, comm=None), plugin.artn.return_value


@pytest.mark.parametrize("errors", [[(-1, "first"), (-10, "limit")], [(0, "")], []])
def test_partn_refine_failure(refinement_engine, config_Cu, errors):
    """Report only the last attempt, including a displacement rejection."""
    engine, artn = refinement_engine
    config_Cu.partn.r_max_attempts = len(errors)
    artn.extract.return_value = config_Cu.partn.r_delr_sad_thr
    initial = (-10, "unrelated")
    artn.get_error.return_value = initial
    attempts = 0

    # Only a minimization changes the plugin state. Reading it again is harmless.
    def command(line):
        nonlocal attempts
        if line.startswith("minimize "):
            artn.get_error.return_value = errors[attempts]
            attempts += 1

    engine.lmp.command.side_effect = command
    result = LammpsEngine.partn_refine(engine, config_Cu, 0, zseed=99)
    assert attempts == len(errors)
    err = pickle.loads(pickle.dumps(result)).err_value()
    assert err.type == ErrorType.EVENT_NOT_FOUND
    last = errors[-1] if errors else initial
    assert err.details == last
    if errors:
        assert err.variables == {"partn_code": last[0], "partn_message": last[1]}
    else:
        assert err.variables is None


def test_partn_refine_accepts_just_below_threshold(refinement_engine, config_Cu):
    engine, artn = refinement_engine
    config_Cu.partn.r_max_attempts = 1
    artn.get_error.return_value = (0, "")
    data = {
        "delr_sad": nextafter(config_Cu.partn.r_delr_sad_thr, 0.0),
        "etot_sad": 0.05,
        "tau_sad": np.zeros((1, 3)),
    }
    artn.extract.side_effect = data.__getitem__
    engine._positions_from_lammps.return_value = data["tau_sad"]

    result = LammpsEngine.partn_refine(engine, config_Cu, 0, zseed=99)
    assert result.is_ok()
    assert result.ok_value().refined == "T"


class TestLammpsEngineSerial(EngineContractTests):
    @pytest.fixture(autouse=True)
    def setup(self, require_serial, lammps_config_Ni, system):
        self.config = lammps_config_Ni
        self.system = system

    def make_engine(self):
        return Engine.create("lammps", config=self.config, comm=None)

    def make_test_extension(self, engine) -> EngineExtension:
        return _ComputeKineticEnergy(engine=engine)

    def make_conflicting_extension(self, engine) -> EngineExtension:
        return _ConflictingExtension(engine=engine)

    def test_kinetic_energy_returns_float(self):
        """_ComputeKineticEnergy.get_kinetic_energy() returns a float."""
        engine = self.make_engine()
        engine.start()
        self.initialize(engine)
        _ComputeKineticEnergy(engine=engine)
        ke = engine.get_kinetic_energy()
        assert isinstance(ke, float)
        engine.close()


@pytest.mark.mpi
class TestLammpsEngineMPI(EngineContractTests):
    """
    Run with: mpirun -n 4 pytest tests/engine/test_engine_lammps.py

    All ranks execute each test collectively.
    Scalar assertions are restricted to rank 0 via is_rank0.
    """

    @pytest.fixture(autouse=True)
    def setup(self, lammps_config_Ni, system):
        from mpi4py import MPI

        self.config = lammps_config_Ni
        self.system = system
        self.comm = MPI.COMM_WORLD
        yield
        MPI.COMM_WORLD.Barrier()

    @pytest.fixture(autouse=True)
    def require_mpi(self):
        from mpi4py import MPI

        if MPI.COMM_WORLD.Get_size() == 1:
            pytest.skip("requires mpirun -n N")

    @property
    def is_rank0(self) -> bool:

        return self.comm.Get_rank() == 0

    def make_engine(self) -> Engine:
        return Engine.create("lammps", config=self.config, comm=self.comm)

    def make_test_extension(self, engine) -> EngineExtension:
        return _ComputeKineticEnergy(engine=engine)

    def make_conflicting_extension(self, engine) -> EngineExtension:
        return _ConflictingExtension(engine=engine)

    def test_kinetic_energy_returns_float(self):
        """_ComputeKineticEnergy.get_kinetic_energy() returns a float on rank 0."""
        engine = self.make_engine()
        engine.start()
        self.initialize(engine)
        _ComputeKineticEnergy(engine=engine)
        ke = engine.get_kinetic_energy()
        if self.is_rank0:
            assert isinstance(ke, float)
        engine.close()


class _ComputeKineticEnergy(EngineExtension):
    """Test extension: adds get_kinetic_energy() via a LAMMPS compute."""

    def __init__(self, engine):
        super().__init__(engine)

    def get_kinetic_energy(self) -> float | None:
        compute_id = "test_ke"
        reduce_id = "test_ke_reduce"
        if not self.engine._has_compute(compute_id):
            self.engine.lmp.command(f"compute {compute_id} all ke/atom")
            self.engine.lmp.command(
                f"compute {reduce_id} all reduce sum c_{compute_id}"
            )
        self.engine.lmp.command("run 0 post no")
        result = self.engine.lmp.extract_compute(reduce_id, 0, 0)
        if self.engine._is_rank0:
            return float(result)
        return None


class _ConflictingExtension(EngineExtension):
    """Test extension: same method name as _ComputeKineticEnergy to test conflict detection."""

    def __init__(self, engine):
        super().__init__(engine)

    def get_kinetic_energy(self) -> None:
        pass
