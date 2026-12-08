# Experiment A on ibm_kingston, 2026-12-07 (jobs dcbii286hquc73a95f30, dcbiiasaia7s73et0geg)
Qubits 55, 59, 75, 74; 16 basis-state starts x 4000 shots = 64,000 records of 8 outcomes; s.e. of one correlator 0.0040.

| quantity | main run (48 CZ) | ZZ control, phi = 0.05 (96 CZ) |
|---|---|---|
| one-point chi2 (8 dof) | 20.1 (p = 0.01) | 46.7 |
| three-point chi2 (56 dof) | 88.4 (p = 0.004) | 227.3 |
| largest one-point / three-point | 0.011 / 0.014 | 0.017 / 0.026 |
| asymmetry A (sampling floor) | 0.036 (0.030 +- 0.002) | 0.054 (0.030 +- 0.002) |
| two-setting distance (floor) | 0.115 (0.114 +- 0.007) | 0.172 (0.115 +- 0.007) |
| two-point correlators / ideal (slope) | 0.95 | 0.93 |
| three-point vs ideal ZZ prediction | slope 0.08 +- 0.09 against the phi = 0.05 template (effective phi = 0.004 +- 0.004) | slope 1.10, correlation 0.86 |

Reading: the symmetry holds at the 1% level on real hardware; a small residual breaking (~3 sigma overall) is present and is NOT ZZ-shaped. The deliberate ZZ rotation is detected at > 10 sigma and its three-point pattern matches the parameter-free prediction (slope 1.10). Two-point correlators retain 95% of their ideal size. From |1111> the mean outcome is 0.066 vs 0.047 ideal (from |0000>: -0.045 vs -0.047): consistent with relaxation toward |0>, i.e. nonunital error, the class the paper predicts shows up in one-point functions.
Analysis scripts: hardware/record_hw.py (analyse_A, exact_record_distribution); template fit done ad hoc on 2026-12-07.

# Experiment C on ibm_kingston, 2026-12-07 (fixed random matchgate block, 2 periods per measurement, start |0...0>, 6 circuits)
Record fidelity = V_hat / <x_model^2>; values per visit (visit k = the k-th time each qubit is measured). V in units of the free law 1/(N-1).

| run | job | visit 1: model V, V_hat, fidelity | later visits: model V, fidelity |
|---|---|---|---|
| n = 12, T = 24 (1056 CZ) | dcbilk247qes73bmorkg | 2.04, 1.54, 0.76 | v2: 1.52, 0.66 |
| n = 12, T = 48 | dcbimsq47qes73bmotj0 | 2.04, 1.59, 0.78 | v2-4: 1.51-1.55, 0.59 / 0.51 / 0.55 |
| n = 24, T = 24 (2208 CZ) | dcbillq47qes73bmorn0 | 3.00, 2.00, 0.67 | - |
| n = 24, T = 72 | dcbimr06hquc73a95lk0 | 2.99, 1.95, 0.65 | v2-3: 2.49 / 2.44, 0.54 / 0.57 |
Whole-run fidelities (analysis files): 0.72, 0.62, 0.67, 0.59 (+- 0.03).
Reading: visit 1 is reproducible between runs (0.76 vs 0.78; 0.67 vs 0.65). Fidelity drops after the first visit and then stays flat (0.51-0.59): errors older than the filter memory are forgotten, as the noise simulations predicted. The model's steady-state predictability is 1.5x (n = 12) and 2.5x (n = 24) the Gaussian-Haar law: the fixed-circuit excess, here mixed with the shallow-depth (2-period) excess. V_dev >= V_hat^2/V_model gives V_dev(N-1) >= 0.4-0.8, so the data do NOT show the device itself above the free law.
Usage: A runs 0.33 units each, C runs about 0.04 each.

# 48 qubits (experiment C, two identical jobs, 18,048 CZ and 96 mid-circuit measurements per circuit)
| job file | visit 1 fidelity | visit 2 fidelity | total fidelity | significance of V_hat |
|---|---|---|---|---|
| C_ibm_kingston_20261207_165853 | 0.602 | 0.550 | 0.579 | 57 sigma |
| C_ibm_kingston_20261207_165908 | 0.601 | 0.529 | 0.569 | 56 sigma |
Model V(N-1): 4.3 (visit 1), 3.5 (visit 2). Fidelity vs size at visit 1: 0.78 (12), 0.65 (24), 0.60 (48); steady state ~0.55 at all three sizes.

# Experiment A rerun, 256,000 shots (s.e. 0.0020)
- one-point: [-0.0007 -0.0002 0.0006 0.0158 0.0013 -0.0043 -0.0021 0.0112]; chi2 102/8. The breaking sits on measurements t = 3, 7, i.e. the 4th qubit of the line (physical qubit 74). Same pattern in run 1 (one-point correlation between runs 0.83).
- One-parameter model: readout on that qubit reports 0 for a true 1 with probability e. Best e = 1.35%: one-point residual chi2 9.2/8 (fully explained); three-point chi2 144 -> 109 (56 dof).
- Remaining three-point breaking: rms ~0.003, not ZZ-shaped (run 1 template fit phi = 0.004 +- 0.004). Candidates: relaxation during measurement, leakage. Not identified.
- A = 0.027 (floor 0.015 +- 0.001); two-setting 0.074 (floor 0.057 +- 0.004).
Reading: the model-free test localises a faulty readout to one physical qubit and quantifies it (1.35% asymmetric flip) with no simulation of the circuit. Worth checking against IBM's calibration data for qubit 74 on 2026-12-07.
