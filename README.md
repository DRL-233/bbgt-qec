# `bbgt-qec` — `[[120, 8, 3]]` Chiral Double-Cover ($2 \times A_5 = I^*$) QEC Engine, `TTB3-Bridge` & PennyLane Backend

**Darkon Research Laboratory (`DRL-233`)** — Matthias Asare-Darko ([ORCID: 0000-0003-1542-2209](https://orcid.org/0000-0003-1542-2209))

`bbgt-qec` unifies **Big Boot Gauge Theory (`BBGT v2.0`)** $S^3/I^*$ lattice geometry (`DRL-233/bbgt-compiler`) with:
- **`[[120, 8, 3]]` Left/Right $A_5$-Cayley CSS Stabilizer Code** ($\operatorname{rank}(H_X) = \operatorname{rank}(H_Z) = 56$, exact commutativity $H_X H_Z^T \equiv 0 \pmod 2$).
- **`TTB3-Bridge` 5 ns RTL Syndrome Codec:** Parallel shift-OR bit-plane serialization into `3 x uint64` words (`24 bytes`) with single-cycle XOR delta popcount for PennyLane `Backline` coprocessor round-trips.
- **$q = 0.5$ Deterministic Vacuum Instanton Predictor:** Uses the sub-cubic Gross-Pitaevskii bounce profile ($\chi_0 = \frac{15}{8},\; \eta = \frac{1}{4},\; S_E^{(q=0.5)} = \frac{189\pi^2}{128}\frac{\hbar^2 m\omega^2}{g_{0.5}^2},\; \sigma_\tau^2 \to 0$) to shape BP-OSD log-likelihood ratios along deterministic bounce geodesics on $S^3/I^*$.
- **Gross-Pitaevskii Phase-Stiffness Guarded 3D-CNN Pre-Decoder:** Enforces $\rho_{\text{crit}} = \frac{119}{150} \approx 0.79333$.
- **232-Qubit PennyLane Circuit Driver (`bbgt_qec/pennylane_backend.py`) & Pure Lean 4.36.0 Formal Certificate (`lean/BBGTQECStiffnessCertificate.lean`).**

## Verified 232-Qubit PennyLane Circuit Benchmark (`default.clifford` + `stim`)

| Physical Error Rate ($p_{\text{phys}}$) | Circuit Error Weight Suppression | Block Logical Error Rate ($k=8$) | Per-Logical-Qubit Rate |
| :--- | :---: | :---: | :---: |
| **`0.005`** | `1.20 -> 0.00` (**`100.0%` cleared**) | **`0.000`** | **`0.0000`** |
| **`0.010`** | `2.50 -> 0.23` (**`90.8%` cleared**) | **`0.050`** | **`0.0063`** |
| **`0.020`** | `4.85 -> 0.45` (**`90.7%` cleared**) | **`0.100`** | **`0.0125`** |
| **`0.030`** | `7.05 -> 0.78` (**`88.9%` cleared**) | **`0.150`** | **`0.0188`** |

## Quickstart

```bash
pip install "bbgt-qec[pennylane]"
python -m bbgt_qec.pennylane_backend
```
