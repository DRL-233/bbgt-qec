from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bbgt_qec import BBGTUnifiedQEC, DeterministicInstantonPredictor, TTB3BridgeCodec
from bbgt_qec.pennylane_backend import PennyLaneBBGTQEC

def test_icosahedral_css_code_and_ttb3():
    engine = BBGTUnifiedQEC(codata_epoch="2022", grid_dim=6)
    assert engine.n_qubits == 120 and engine.k_logical == 8 and engine.d_exact == 3
    assert engine.rank_X == 56 and engine.rank_Z == 56
    assert np.all((engine.H_X @ engine.H_Z.T) % 2 == 0)
    assert TTB3BridgeCodec.RTL_LATENCY_NS == 5.0
    assert abs(DeterministicInstantonPredictor.CHI_0 - 1.875) < 1e-12

def test_all_120_single_qubit_faults():
    engine = BBGTUnifiedQEC(codata_epoch="2022", grid_dim=6)
    for q in range(120):
        x_err, z_err = np.zeros(120), np.zeros(120)
        x_err[q] = 1.0
        out = engine.decode_cycle(x_err, z_err, p_prior=0.01)
        assert not out["logical_error"]

def test_pennylane_232_qubit_circuit():
    pl_qec = PennyLaneBBGTQEC(codata_epoch="2022")
    alg = pl_qec.verify_pennylane_stabilizer_algebra()
    assert alg["total_wires"] == 232 and alg["all_commuting"]
    res = pl_qec.run_circuit_qec_round(p_phys=0.005, seed=1000)
    assert not res["logical_error"]

if __name__ == "__main__":
    test_icosahedral_css_code_and_ttb3()
    print("[PASS] test_icosahedral_css_code_and_ttb3")
    test_all_120_single_qubit_faults()
    print("[PASS] test_all_120_single_qubit_faults (120/120 corrected)")
    test_pennylane_232_qubit_circuit()
    print("[PASS] test_pennylane_232_qubit_circuit (232-wire Clifford circuit verified)")
