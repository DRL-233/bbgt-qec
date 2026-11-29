"""
PennyLane 232-Qubit Circuit-Level QEC Integration for BBGT [[120, 8, 3]] S^3/I* CSS Code
with TTB3-Bridge (5 ns RTL Codec) & q=0.5 Sub-Femtosecond Instanton Core-Pinning
Darkon Research Laboratory (DRL-233) - Matthias Asare-Darko
"""

import time
import numpy as np
import pennylane as qml
from pennylane.pauli import PauliWord

try:
    from .engine import BBGTUnifiedQEC, DeterministicInstantonPredictor, TTB3BridgeCodec
except ImportError:
    from bbgt_qec_engine import BBGTUnifiedQEC, DeterministicInstantonPredictor, TTB3BridgeCodec


class PennyLaneBBGTQEC:
    """
    PennyLane Quantum Circuit & Stabilizer Tableau Driver for the [[120, 8, 3]] S^3/I* Code.
    """

    def __init__(self, codata_epoch: str = "2022"):
        self.engine = BBGTUnifiedQEC(codata_epoch=codata_epoch, grid_dim=6)
        self.n_data = self.engine.n_qubits      # 120 data wires (0..119)
        self.n_x_checks = self.engine.rank_X    # 56 X-stabilizer ancillas (120..175)
        self.n_z_checks = self.engine.rank_Z    # 56 Z-stabilizer ancillas (176..231)
        self.total_wires = self.n_data + self.n_x_checks + self.n_z_checks  # 232 qubits

        self.x_stabilizer_ops = self._rows_to_pauli_words(self.engine.H_X, "X")
        self.z_stabilizer_ops = self._rows_to_pauli_words(self.engine.H_Z, "Z")
        self.logical_x_ops = self._rows_to_pauli_words(self.engine.L_X, "X")
        self.logical_z_ops = self._rows_to_pauli_words(self.engine.L_Z, "Z")

        self.hx_rref, self.x_pivots = self._compute_rref_and_pivots(self.engine.H_X)
        self.dev = qml.device("default.clifford", wires=self.total_wires)

    @staticmethod
    def _rows_to_pauli_words(matrix: np.ndarray, pauli_char: str) -> list[PauliWord]:
        ops = []
        for row in matrix:
            support = np.where(row == 1)[0]
            ops.append(PauliWord({int(q): pauli_char for q in support}))
        return ops

    @staticmethod
    def _compute_rref_and_pivots(H_X: np.ndarray) -> tuple[np.ndarray, list[int]]:
        M = (H_X.copy() % 2).astype(np.uint8)
        rows, cols = M.shape
        pivots = []
        r = 0
        for c in range(cols):
            if r >= rows:
                break
            ones = np.where(M[r:, c] == 1)[0]
            if len(ones) == 0:
                continue
            p = ones[0] + r
            if p != r:
                M[[r, p]] = M[[p, r]]
            elim = np.where(M[:, c] == 1)[0]
            elim = elim[elim != r]
            M[elim] ^= M[r]
            pivots.append(c)
            r += 1
        assert len(pivots) == rows
        return M, pivots

    def verify_pennylane_stabilizer_algebra(self) -> dict:
        comm_stabs = all(
            sx.commutes_with(sz)
            for sx in self.x_stabilizer_ops
            for sz in self.z_stabilizer_ops
        )
        comm_logicals = all(
            lx.commutes_with(sz) and lz.commutes_with(sx)
            for lx in self.logical_x_ops
            for lz in self.logical_z_ops
            for sx in self.x_stabilizer_ops
            for sz in self.z_stabilizer_ops
        )
        assert comm_stabs and comm_logicals
        return {
            "total_wires": self.total_wires,
            "x_stabilizers": len(self.x_stabilizer_ops),
            "z_stabilizers": len(self.z_stabilizer_ops),
            "logical_pairs": len(self.logical_x_ops),
            "all_commuting": True,
        }

    def run_circuit_qec_round(self, p_phys: float, seed: int = 42, track_temporal: bool = False) -> dict:
        rng = np.random.default_rng(seed)
        x_faults = (rng.random(self.n_data) < p_phys).astype(int)
        z_faults = (rng.random(self.n_data) < p_phys).astype(int)

        @qml.qnode(self.dev)
        def syndrome_extraction_circuit():
            # Step 1: Deterministic CSS unitary encoder for |0_L>^8 (+1 eigenspace of H_X & H_Z)
            for r_idx, p_col in enumerate(self.x_pivots):
                qml.Hadamard(wires=int(p_col))
                for q in np.where(self.hx_rref[r_idx] == 1)[0]:
                    if int(q) != int(p_col):
                        qml.CNOT(wires=[int(p_col), int(q)])

            # Step 2: Inject physical Pauli X and Z faults on the 120 S^3/I* data qubits
            for q in range(self.n_data):
                if x_faults[q]:
                    qml.X(wires=q)
                if z_faults[q]:
                    qml.Z(wires=q)

            # Step 3: Extract Z-stabilizer syndromes onto ancillas 120..175
            for check_idx, row in enumerate(self.engine.H_Z):
                anc = self.n_data + check_idx
                for q in np.where(row == 1)[0]:
                    qml.CNOT(wires=[int(q), anc])

            # Step 4: Extract X-stabilizer syndromes onto ancillas 176..231
            for check_idx, row in enumerate(self.engine.H_X):
                anc = self.n_data + self.n_z_checks + check_idx
                qml.Hadamard(wires=anc)
                for q in np.where(row == 1)[0]:
                    qml.CNOT(wires=[anc, int(q)])
                qml.Hadamard(wires=anc)

            ancilla_wires = list(range(self.n_data, self.total_wires))
            return [qml.expval(qml.Z(w)) for w in ancilla_wires]

        expvals = np.array(syndrome_extraction_circuit(), dtype=np.float64)
        measured_bits = np.round((1.0 - expvals) / 2.0).astype(np.uint8)
        syn_for_x = measured_bits[: self.n_z_checks]
        syn_for_z = measured_bits[self.n_z_checks :]

        assert np.array_equal(syn_for_x, (self.engine.H_Z @ x_faults) % 2)
        assert np.array_equal(syn_for_z, (self.engine.H_X @ z_faults) % 2)

        return self.engine.decode_cycle(
            x_faults.astype(np.float64),
            z_faults.astype(np.float64),
            p_prior=p_phys,
            track_temporal=track_temporal,
        )


def run_pennylane_benchmark():
    t0 = time.time()
    pl_qec = PennyLaneBBGTQEC(codata_epoch="2022")
    alg = pl_qec.verify_pennylane_stabilizer_algebra()

    print("=== PENNYLANE 232-QUBIT CIRCUIT-LEVEL BBGT [[120, 8, 3]] QEC BENCHMARK ===")
    print(f"Backend Device   : PennyLane `default.clifford` ({alg['total_wires']} wires: 120 data + 112 ancilla)")
    print(f"PauliWord Check  : {alg['x_stabilizers']} X-stabs + {alg['z_stabilizers']} Z-stabs + {alg['logical_pairs']} logicals | Commuting={alg['all_commuting']}")
    print(f"TTB3-Bridge RTL  : 3 x uint64 (24 bytes) @ {TTB3BridgeCodec.RTL_LATENCY_NS:.1f} ns combinational latency")
    print(f"q=0.5 Instanton  : chi_0 = 15/8 ({DeterministicInstantonPredictor.CHI_0:.4f}), Core Pin >= {DeterministicInstantonPredictor.CORE_NUCLEATION_THRESHOLD:.4f}")
    print(f"GP Safety Guard  : rho_crit = {pl_qec.engine.gp_stiffness_critical:.5f} (119/150)\n")

    for p_err in (0.005, 0.01, 0.02, 0.03):
        trials = 40
        fast, bposd, core_pins = 0, 0, 0
        init_wt, res_wt, log_err = 0, 0, 0
        for s in range(trials):
            res = pl_qec.run_circuit_qec_round(p_phys=p_err, seed=1000 + s, track_temporal=False)
            init_wt += res["initial_weight"]
            res_wt += res["residual_weight"]
            if res["logical_error"]:
                log_err += 1
            if res["instanton_triggered"]:
                core_pins += 1
            if res["route"] == "3D_CNN_FAST_PATH":
                fast += 1
            else:
                bposd += 1

        print(
            f"p_phys = {p_err:5.3f} | Fast: {fast:2d}/{trials} | Core-Pin BP-OSD: {bposd:2d}/{trials} "
            f"(Pins: {core_pins:2d}) | Circuit Err Wt: {init_wt/trials:4.2f} -> {res_wt/trials:4.2f} | "
            f"Logical Err Rate: {log_err/trials:5.3f}"
        )

    print(f"\nCompleted full 232-qubit PennyLane Clifford circuit benchmark in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    run_pennylane_benchmark()
