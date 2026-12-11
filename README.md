# Free and chaotic dynamics in the measurement record of a quantum processor

Reproducibility package for the paper by Dino Škrgić (University at Buffalo), Dado Škrgić (University of Zagreb) and
Dejan Stojkovic (University at Buffalo).
It holds the manuscript source, every script and data file behind the numbers and figures, the raw records of the
IBM Quantum (ibm_kingston) runs, and Lean 4 proofs of the exact algebra.

claude assisted in writing this repository

## Layout
| Folder | Contents |
|---|---|
| `paper/` | `record.tex`, `refs.bib`, figures (`figs/`), `make_fig3.py` (Fig. 3) |
| `v6/code/` | Fixed-dynamics simulations (`e1_floquet.py`: fixed Haar brickwork; `e3_fixed_match.py`, `e3b_fixed_match_longtime.py`: fixed matchgate brickwork), hardware analysis (`hw_A_corr.py`, `hw_C_visits.py`), `make_figures_v6.py` (Figs. 1, 2, 4, 5, 6, 7; writes `v6/data/figure_numbers.json`); `ring_check_independent.py` (dense check of the ring circuits, own code) |
| `contrib/` | Gate-by-gate state-vector simulator for fixed Haar brickwork circuits at n = 14 to 18, the one-step prediction per circuit, the end-gate model, ring circuits and the matchgate two-point sum (Sec. IV B, Sec. V, App. F). See `contrib/README.md`; `python contrib/validate.py` runs its nine checks. The per-step raw trajectories (about 100 MB) are not included and are regenerated with `--raw` |
| `v6/data/` | Outputs of the fixed-dynamics runs (jsonl, one line per circuit) and of the hardware analysis |
| `code/core/`, `code/prxq/` | Monitored SYK/GUE/free-fermion toolkit and the scripts for the random-circuit theorem, Beta law, finite-dt (OTOC) correction, symmetry, sum rule and noise analysis |
| `code/checks/` | Independent brute-force checks that share no code with the rest |
| `data/` | Outputs of `code/` (core, prxq) |
| `hardware/` | Qiskit circuits and Gaussian verifier (`record_hw.py`, `run_experiment.py`, `validate.py`), raw records and per-job analysis of every ibm_kingston job (`results/`), the experiment-A analysis note, and earlier noisy emulations (`results_v5_emulations/`) |
| `hardware/calibration/` | IBM's stored calibration of ibm_kingston at the time of the experiment-A jobs and on 10 Dec (`calibration_lookup.py`, read-only, no device time); compared with the record by `v6/code/hw_A_calibration.py` (App. G) |
| `lean/` | Lean 4 + Mathlib proofs: outcome-flip symmetry (Theorem 2), the q mod 4 sign rule, and the algebraic part of Theorem 1. See `lean/README.md` |

## Quick check (about 1 minute)
    pip install -r requirements.txt
    python reproduce_all.py --quick
Twelve checks, each compared with the value in the paper (independent brute-force checks, antiunitary rule, random-circuit
theorem and Beta law, Hamiltonians at long dt, one-step OTOC formula, free-fermion finite dt, symmetry from a product start,
symmetry under noise, two-point sum rule, fresh-step control, matchgate depth, noisy estimator).

## Figures and numbers
    python v6/code/make_figures_v6.py            # Figs. 1, 2, 4, 5, 6, 7 and v6/data/figure_numbers.json
    python paper/make_fig3.py                    # Fig. 3
    python -I v6/code/hw_A_corr.py . v6/data/hw_A_corr.json   # experiment A: correlators, readout fit, ZZ control
    python -I v6/code/hw_C_visits.py .                        # experiment C: record fidelity per visit
    python -I v6/code/hw_A_calibration.py .                   # experiment A against IBM's calibrated readout errors
    python -I v6/code/hw_A_readout_check.py .                 # readout check of 11 Dec (contrib/data/hw), from the raw counts
Production runs for fixed dynamics (hours on a few cores; outputs as in `v6/data/`):
    python -I v6/code/e1_floquet.py . haar 12 24 12           # fixed Haar brickwork, n = 12, L = 2n, seeds 1-12
    python -I v6/code/e3_fixed_match.py dis 32 32 10          # fixed disordered matchgates, n = 32, L = n
    TMULT=40 T0MULT=10 python -I v6/code/e3b_fixed_match_longtime.py clean 32 64 10   # long runs, clean circuits
`python reproduce_all.py --full` reruns the production scripts of `code/prxq`.

## Hardware
All runs used ibm_kingston through Qiskit Runtime (Open plan), with no error mitigation, dynamical decoupling, readout
correction or postselection. Job IDs are in Appendix G of the paper and in each result file (`meta.job_id`). To rerun,
save an IBM Quantum account as described in `hardware/README_HARDWARE.md`.

## Requirements
Python 3.10+, numpy, scipy, matplotlib; qiskit, qiskit-aer and qiskit-ibm-runtime for `hardware/` only.
Lean 4 (v4.37.0-rc2) and Mathlib for `lean/` only.

## License
To be chosen by the authors before the repository is made public.
