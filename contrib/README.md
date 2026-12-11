# contrib: fixed chaotic circuits beyond n = 12

Extends the test of Sec. IV A (fixed Haar brickwork circuits, Fig. 2a) from n = 12 to n = 14, 16 and 18, and
evaluates the one-step formula of Sec. IV B (Eq. onestep: two-point correlator and OTOC of consecutively measured
qubits) for every circuit, which predicts the circuits that approach the law slowly. These circuits are slow
because of the two open ends of the chain; `edge_mode.py` computes the effect from the gates near an end, and the
`--ring` modes of `onestep.py` repeat everything for circuits closed into a ring.
Results, the text proposed for the paper, limitations and referee questions are in `RESULTS.md`.

## What is here
| File | Purpose |
|---|---|
| `svsim.py` | Simulator: circuits of `g1_circuits.floquet('haar', n, seed)` as lists of two-qubit gates, the random stream of `e1_floquet.py`, a numpy reference back end, the loader of the C kernel, statistics |
| `sv_kernel.c` | C kernel: one trajectory, gate by gate, in place; no 2^n x 2^n matrix. Compiled on first use with `cc` into `build/` |
| `run_floquet_sv.py` | Command line: one JSON line per circuit, same keys as `v6/code/e1_floquet.py` plus errors and time windows |
| `validate.py` | Nine checks against `g1_circuits.py`, the unmodified `e1_floquet.py`, `v6/data` and the numbers in the paper |
| `run_production.sh`, `run_small_n.sh` | The exact queues that produced `data/` |
| `make_figure.py` | Summary table, `data/summary.json`, `data/summary_table.md`, `figs/fig_fixed_haar_vs_n.pdf` |
| `onestep.py`, `corr_kernel.c` | One-step prediction per circuit without any 2^n x 2^n matrix: correlator of consecutive outcomes from basis states, OTOC from random states. Modes: `check` (against dense matrices), `run`, `scan`, `scanotoc`, `extend`, `extendsim`, `ringsim`, `table`, `scantable`, `figure`; with `--ring` the circuit has one more Haar gate on the qubits (n-1, 0) |
| `edge_mode.py` | Correlator of the qubits near an end of the open chain from the gates near that end alone (operators on the first R sites, no 2^n object). Modes: `check` (against exact correlators), `compare` (against the scans), `seeds` (circuits of the paper's ensemble), `ensemble` (independent random ends), `table`, `figure` (`figs/fig_slow_fraction.pdf`) |
| `by_position.py` | V(D+1) resolved by the measured qubit, from the per-step biases stored with `--raw`; compares each qubit with its one-step value. Writes `data/by_position.jsonl`, `data/by_position_summary.json`, `figs/fig_by_position.pdf` |
| `check_precision.py` | Single against double precision on identical trajectories for a short run at any size |
| `extra_checks.py` | Side checks: runs ten times longer at n = 8 and 10; seeds 13 and above at n = 10 and 12. Writes `data/extra_checks.json` |
| `matchgate_twopoint.py` | Matchgate note: exact two-point sum of every fixed matchgate circuit against its sampled V(N-1); `figs/fig_matchgate_twopoint.pdf` |
| `hw_readout_check.py` | Proposed hardware job (40 circuits): direct readout check of the four qubits, the measurement sequence without gates, and experiment A, on a forced layout. Emulated only, not run on a device |
| `data/fixed_haar_gatewise_2026-12-09.jsonl` | Production: n = 12 (check), 14, 16, 18 |
| `data/fixed_haar_gatewise_small_n_2026-12-09.jsonl` | n = 4 to 12 at L = n, 2n, 4n, same seeds as the paper |
| `data/long_runs_2026-12-09.jsonl`, `data/more_seeds_haar_2026-12-09.jsonl` | Input of `extra_checks.py` |
| `data/onestep_haar.jsonl` | One-step prediction for seeds 1 to 12 at L = n, 2n, 4n (n = 8 to 18) |
| `data/onestep_scan_haar.jsonl`, `data/onestep_scan_otoc_haar.jsonl` | The same for seeds 13 and above: correlator term at every depth up to 4n, OTOC term at 2n and 4n |
| `data/onestep_profile_haar.jsonl` | Correlator term at every depth up to 8n for seeds 1 to 12, n = 8, 10, 12 |
| `data/onestep_extend_haar.jsonl`, `data/onestep_extend_sim.jsonl`, `data/onestep_tests_2026-12-09.jsonl` | The end gates of a slow circuit in longer chains (prediction and full simulation); full simulations of circuits picked from the scan |
| `data/onestep_ring_haar.jsonl`, `data/onestep_scan_ring_haar.jsonl`, `data/onestep_scan_otoc_ring_haar.jsonl`, `data/ring_haar_2026-12-09.jsonl` | Ring circuits: one-step predictions, scans, and full simulations (`ringsim`) |
| `data/edge_compare.jsonl`, `data/edge_seeds.jsonl`, `data/edge_ensemble.npz`, `data/edge_summary.json` | Edge model: per-circuit values for the scanned circuits and for seeds 1 to 1000 at n = 10 to 16, correlators of 3000 independent random ends, summary |
| `data/validation/` | Output of `e1_floquet.py` rerun here, and the single-precision checks |
| `data/clean_matchgate_gates_*.jsonl` | Output of the unmodified `v6/code/e3_fixed_match.py` for many gates |
| `data/matchgate_twopoint.jsonl`, `data/matchgate_s_only.jsonl` | Cache of the exact two-point sums (with and without sampled V) |
| `data/hw/` | Emulator output of `hw_readout_check.py` |

## Commands
    pip install -r requirements.txt                       # numpy, scipy, matplotlib; a C compiler (cc) for the fast kernel
    python contrib/validate.py                            # about 1 minute; --full adds n = 10 against e1_floquet.py
    python contrib/run_floquet_sv.py --estimate 14 16 18 20     # measured throughput and runtimes on this machine
    python contrib/run_floquet_sv.py 14 28 12 --out contrib/data/my.jsonl     # n = 14, L = 2n, seeds 1-12
    PY=python W=8 sh contrib/run_production.sh            # everything in data/fixed_haar_gatewise_2026-12-09.jsonl and the n = 16 rings (resumable)
    PY=python W=2  sh contrib/run_small_n.sh              # n <= 12
    python contrib/make_figure.py                         # table, summary.json, figure
    python contrib/extra_checks.py                        # long runs and extra seeds
    python contrib/by_position.py                         # variance by measured qubit (needs the runs made with --raw contrib/data/raw)

The per-step biases in `contrib/data/raw/` (104 MB, one file per circuit) are not committed; they are on the machine
that ran the simulations and are rewritten by any run with `--raw contrib/data/raw`. `data/by_position.jsonl` holds
everything `by_position.py` derives from them.
    python contrib/onestep.py check                       # one-step estimators against dense matrices, n = 6, 8, 10
    python contrib/onestep.py run 12 1 12                 # prediction for n = 12, seeds 1-12, at L = n, 2n, 4n
    python contrib/onestep.py scan 14 13 212 --K 1024     # correlator term at every depth up to 4n, seeds 13-212
    python contrib/onestep.py scanotoc 14 13 212          # OTOC term at L = 2n and 4n for the same circuits
    python contrib/onestep.py table                       # prediction against every stored simulation
    python contrib/onestep.py scantable                   # distribution of the predicted excess over circuits
    python contrib/onestep.py extend 12 6 18 --side left  # the left end gates of (n = 12, seed 6) in chains of 12 to 18 qubits
    python contrib/onestep.py figure                      # figs/fig_onestep.pdf
    python contrib/onestep.py scan 12 13 212 --K 1024 --ring     # the same modes for ring circuits: run, scan, scanotoc, table, scantable
    python contrib/onestep.py ringsim 12 1 12 --mult 2 --workers 8   # full simulation of ring circuits, seeds 1-12, L = 2n
    python contrib/onestep.py ringsim 12 1 1 --mult 2 --toff 2000    # the same circuit with independent trajectories (data/ring_repeats_haar.jsonl)
    python contrib/edge_mode.py check                     # edge model against exact end correlators, n = 10
    python contrib/edge_mode.py compare --R 8             # edge model for every scanned circuit
    python contrib/edge_mode.py ensemble --ends 3000 --R 8 --lmax 128    # independent random ends (about half an hour)
    python contrib/edge_mode.py seeds 16 1 1000           # edge model for the first 1000 circuits of the paper's ensemble at n = 16
    python contrib/edge_mode.py table                     # comparison with the scans, decay factors, predicted fractions
    python contrib/edge_mode.py figure                    # figs/fig_slow_fraction.pdf
    python contrib/check_precision.py 18 36 4 90          # c64 against c128: n, L, trajectories, measurements
    python -I v6/code/e3_fixed_match.py clean 16 32 1000 > contrib/data/clean_matchgate_gates_n16_L32.jsonl   # the paper's script, 1000 gates
    python contrib/matchgate_twopoint.py                  # two-point sums of all sampled matchgate circuits, table, figure
    python contrib/matchgate_twopoint.py sdist clean 128 256 100     # two-point sum alone, no sampling, any size
    python contrib/hw_readout_check.py emulate            # the proposed hardware job on the local emulator (see RESULTS.md, Sec. 6)

`run_floquet_sv.py N L DRAWS` is the counterpart of `python -I v6/code/e1_floquet.py . haar N L DRAWS`: same seeds
1..DRAWS, 500 trajectories, max(300, 30 n) measurements, statistics from the last two thirds. Options: `--s0`
first seed (the seeds run are s0..DRAWS, so DRAWS is the last seed, not a count), `--nseq`, `--T`, `--toff` (trajectory-seed offset, 1000 as in `e1_floquet.py`), `--dtype c128|c64`,
`--backend c|numpy`, `--workers`, `--out FILE` (append and skip finished circuits), `--raw DIR` (save the biases
x of every trajectory and step; not committed, 1 to 2 MB per circuit; `by_position.py` reads them and its output
is committed).

## Output format
One JSON object per circuit. The first nine keys are those of `v6/data` and mean the same:
`fam, n, L, mode, seed, V_ratio` = V(D+1), `I_ratio` = I/I(D), `m4` = E[x^4]/V^2, `m4_beta` = 3(D+1)/(D+3).
Added keys:
- `V_err`: standard error of `V_ratio` from the scatter of the 500 per-trajectory means (trajectories are
  independent, so correlations in time inside a trajectory are accounted for);
- `m4_err`: jackknife error of `m4` over trajectories;
- `V_first_third`, `V_mid_third`, `V_last_third`, `V_thirds_err`: V(D+1) in the discarded first third and in the
  two halves of the statistics window;
- `V_sweeps`: V(D+1) in each successive block of n measurements (one visit to every qubit);
- `nseq, T, toff, backend, dtype, seconds`.

## Method
The state of each trajectory is a vector of 2^n amplitudes. One brickwork period is n-1 two-qubit gates; each is one
in-place sweep over the vector (qubit 0 is the most significant bit, as in `np.kron(eye(2**i), G, eye(2**(n-i-2)))`).
The period is applied L times, the measured qubit's two weights are summed, the outcome is drawn, the state is
projected and renormalised. Trajectories are independent and run on separate threads. Memory is 16 bytes per
amplitude per trajectory (500 trajectories: 0.13 GB at n = 14, 0.5 GB at n = 16, 2.1 GB at n = 18, 8.4 GB at
n = 20), against 36 dense 2^n x 2^n matrices in `g1_circuits.floquet` (10 GB at n = 12).

The random numbers are drawn exactly as in `e1_floquet.run`: generator `default_rng(1000 + seed)`, real parts of all
initial states, imaginary parts, then one uniform number per trajectory and measurement. The simulation therefore
follows the same trajectories as `e1_floquet.py` and gives the same per-circuit numbers to about 1e-13 wherever
that script can run. This is what `validate.py` checks.

Single precision (`--dtype c64`) stores the amplitudes as float32 and accumulates probabilities in double. It is
used only for n = 18. On identical trajectories it gives the same records as double precision and biases that
differ by a few 1e-7 (see `RESULTS.md`).

## Validation (`python contrib/validate.py`, 9 of 9 pass)
1. The gate lists multiply out to the matrix of `g1_circuits.floquet` exactly (n = 4, 6, 7).
2. Initial states and uniforms are identical to those of `e1_floquet.run`.
3. C kernel against the numpy reference: probabilities and final states agree to 1e-15, with and without cache blocking
   (n <= 10 in `validate.py`; checked by hand to 5e-16 on a few trajectories at n = 14, 16 and 18, the sizes with no other reference).
4. Against the unmodified `e1_floquet.py` with identical seeds, n = 6 and 8 (n = 10 with `--full`): every
   per-circuit V(D+1), I/I(m) and m4 agrees to better than 1e-13. The statistical error of V(D+1) is 0.0045.
5. Against `v6/data` and the paper: n = 8 gives 1.0008 +- 0.0028 (paper 1.001 +- 0.003), n = 10 gives
   1.0088 +- 0.0060 (paper 1.009 +- 0.006), per-circuit values identical to the stored ones to 1e-13; n = 12,
   seeds 4 to 12, identical to `v6/data/fixed_haar_n12_2026-12-08.jsonl` to 1e-13.
6. Single against double precision on identical trajectories.

## Requirements
Python 3.10+, numpy, scipy, matplotlib. A C compiler reachable as `cc` (or `CC=...`) for the fast kernel; without
it the numpy back end is used automatically; on a full batch of 500 trajectories it is ten to thirty times slower
(measured at n = 12 and 14). `hw_readout_check.py` needs qiskit, qiskit-aer and qiskit-ibm-runtime, like `hardware/`.
Tested on macOS 26 (Apple M4 Pro, 12 cores, 24 GB), Python 3.12.9, numpy 2.5.5, scipy 1.18.1, Apple clang 17.
