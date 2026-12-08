# Running the two experiments on an IBM processor

Everything here was tested on emulators only. No job has been submitted to a real device from this package: the workspace it was built in cannot reach IBM's service and has no account. The submission path uses the same sampler interface as the emulation, but the first real run should be treated as a test.

## What is in this folder
- `record_hw.py`: circuits, exact references, Gaussian verifier and analysis for both experiments.
- `run_experiment.py`: emulate, submit, fetch and analyse.
- `validate.py`: five checks of the conventions (matchgates compile to two CZ gates; Qiskit circuits agree with an independent numpy reference; the verifier reproduces exact record probabilities to 1e-16; the experiment-A circuit is exactly symmetric and a ZZ angle breaks it; bit order of sampled records). All pass.
- `results/`: emulation outputs quoted below.

Requirements: `pip install qiskit qiskit-aer qiskit-ibm-runtime` (tested with 2.6.3, 0.18.4, 0.52.1), numpy, scipy.

## Experiment A: outcome-reversal test (run this first)
Four qubits in a line, one fixed matchgate circuit, 8 mid-circuit Z measurements (qubits 0, 1, 2, 3, 0, 1, 2, 3), one brickwork period (three matchgates, six CZ gates) before each measurement: 48 CZ gates per circuit. The circuit is run from all 16 computational-basis initial states with equal shots; their mixture is the maximally mixed state, for which the theory says P(s) = P(−s). The analysis needs no simulation of the circuit.

What is reported: the eight one-point functions ⟨s_t⟩ and the 56 three-point correlators (all predicted to be zero), their chi-square, the asymmetry A with its sampling floor, and the two-setting test P_0000(s) against P_1111(−s). The largest two-point correlator is printed for scale: it is allowed by the symmetry and is about 0.75 for this circuit.

A control run adds a deliberate rotation exp(−iφ Z Z) after every matchgate (`--phi 0.05`). It should produce three-point correlators of about 0.02 while the one-point functions stay at zero. The control has 96 CZ gates.

Emulation results (64,000 shots unless stated; statistical error of one correlator 0.004):
| run | largest one-point | largest three-point | chi-square / 64 | A (sampling floor) |
|---|---|---|---|---|
| ideal | 0.005 | 0.008 | 42 | 0.025 (0.029 ± 0.002) |
| Heron noise model | 0.005 | 0.010 | 70 | 0.033 (0.030 ± 0.002) |
| Heron noise model, 640,000 shots (error 0.0013) | 0.007 (5.9σ) | 0.005 (3.8σ) | 144 | 0.011 (0.009 ± 0.001) |
| Heron noise model, ZZ angle 0.05 | 0.008 | 0.024 (6.1σ) | 206 | 0.044 (0.030 ± 0.002) |

Reading: with the emulated noise of `ibm_kingston` the symmetry holds to better than 1%. At ten times the statistics the nonunital errors of the device show up as a shift of the one-point functions of about 0.005, as the paper predicts for decay and readout asymmetry, while the three-point correlators stay near the sampling floor. The ZZ control is detected at six standard deviations with the default statistics. A real device has error sources the noise model lacks (measurement-induced dephasing of neighbours, leakage, coherent crosstalk), so the real asymmetry may be larger. Whatever it is, the split between one-point and three-point functions says which kind of error is responsible.

## Experiment B: predictability benchmark
Four qubits (N = 8 Majorana modes, law V = 1/7), 200 circuits with fresh Haar-random matchgates, two brickwork periods (12 CZ gates) before each of 12 measurements, start |0000⟩, 50 shots per circuit: 144 CZ gates per circuit and 120,000 measured bits. The verifier is the Gaussian filter in `record_hw.verifier`; it runs in a second.

What is reported: the estimator V̂(N−1); the verifier's own ⟨x_model²⟩(N−1); their ratio, the record fidelity, which is 1 for an ideal device at any depth; the lower bound V̂²/⟨x_model²⟩ on the device's own predictability; and the log-loss estimate of the predictable information.

Emulation results:
| run | V̂(N−1) | ⟨x_model²⟩(N−1) | record fidelity |
|---|---|---|---|
| ideal | 1.087 ± 0.016 | 1.086 ± 0.015 | 1.001 ± 0.006 |
| Heron noise model | 0.884 ± 0.016 | 1.082 ± 0.015 | 0.817 ± 0.007 |

With the emulated noise the record fidelity is 0.82, the log-loss estimate falls from 0.121 to 0.073 bits per measurement, and the bound gives V_dev(N−1) ≥ 0.72 for the device's own predictability. The signal is 50 standard errors above zero with 10,000 shots.

At two periods between measurements the circuits are shallower than the law requires (the ideal value is 1.09, not 1.00; see the depth scan in the paper's appendix), which is why the record fidelity is the number to quote. Use `--periods 4` for a direct test of the law at the price of twice the gates.

## How to run on a device
1. Save an IBM Quantum account once on the machine that will submit (API key and instance from the IBM Quantum Platform dashboard):
   `python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token='YOUR_API_KEY', instance='YOUR_INSTANCE_CRN', set_as_default=True)"`
   Do not put the key in any file of this package.
2. `python hardware/validate.py` (should print ALL PASS).
3. Submit, then collect:
   `python hardware/run_experiment.py submit A --backend ibm_kingston --shots 4000`
   `python hardware/run_experiment.py fetch hardware/results/<file printed by submit>.json`
   The same for `submit A --phi 0.05` (control) and `submit B`.
4. `fetch` saves the raw records and prints the analysis; `analyse <file>` repeats it.

Choice of qubits: the transpiler picks one line of four qubits from the backend's calibration data and uses it for every circuit of the run; the physical qubits are printed and stored in the result file. Use an established Heron processor. IBM's notes for at least one newly released processor said mid-circuit measurement quality was limited at launch.

Device time: experiment A is 16 circuits × 4000 shots, experiment B 200 circuits × 50 shots. With the default repetition delay each shot costs well under a millisecond of execution, so each run should take seconds to a few tens of seconds of QPU time; the free plan's 10 minutes per 28 days should cover A, its control and B. This is an estimate, not a measurement: submit A first and read the usage it reports.

## Things to decide or check on the first real run
- Mid-circuit measurements here use the standard `measure` instruction. IBM also offers a faster `MidCircuitMeasure` instruction on some processors; switching is a one-line change in `record_hw.build_circuit` and worth trying if idle errors dominate.
- `--dd` turns on dynamical decoupling of idle qubits. It was not emulated. The inserted pulses are not matchgates, though each sequence multiplies to the identity; compare runs with and without it before trusting either.
- Readout asymmetry breaks the symmetry at first order. If the one-point functions are nonzero, measure the two readout error rates of the four qubits from the calibration data and compare with the paper's prediction for asymmetric readout before attributing the shift to decay.
- The exact distribution of the experiment-A circuit is available from `record_hw.exact_record_distribution` if a comparison beyond the symmetry test is wanted.
