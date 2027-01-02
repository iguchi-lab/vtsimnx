"""Mixed direct heating/cooling uses the shared PTX and independent balance audit."""
import pytest
from .conftest import requires_solver
from .test_dry_coupling_default import test_reduced_ptx_direct_cooling_fleet as check_fleet

pytestmark = [pytest.mark.physics, requires_solver]


@pytest.mark.parametrize("dt", [60,3600])
@pytest.mark.parametrize("balance", ["mass","volume"])
@pytest.mark.parametrize("units", [2,4])
@pytest.mark.parametrize("with_hrv", [False,True])
@pytest.mark.parametrize("verification", ("physics", "comparison"))
def test_mixed_fleet(verification, solver_workdir, monkeypatch, dt, balance, units, with_hrv):
    check_fleet(verification, solver_workdir, monkeypatch, dt, balance, units, with_hrv, mixed=True)
