# Results, proposed text, limitations

All numbers below are printed by the scripts in this folder (`make_figure.py`, `by_position.py`, `onestep.py`,
`edge_mode.py`, `extra_checks.py`, `matchgate_twopoint.py`, `validate.py`, `check_precision.py`) and stored in
`data/summary.json`, `data/summary_table.md`, `data/by_position_summary.json`, `data/onestep_summary.json`,
`data/onestep_scan_summary.json`, `data/edge_summary.json`, `data/extra_checks.json` and
`data/matchgate_twopoint_summary.json`. Section 9 says what was run and what was not. All runs are
finished (10 December 2026, 20:45 CET); nothing in this file is pending.

In one paragraph: on the open chain the qubits away from the two ends follow the law at every size tested
(n = 14, 16, 18). The measurement of the two or three qubits nearest an end can lie far above it. At L = 2n four
of twelve circuits at n = 16 are 2% to 33% above the law, three of 24 further circuits at n = 14 are 3% to 24%
above, and four of twelve at n = 18 are, one of them with three times the variance of the law and still
9.5% above it at L = 4n. The paper's own Eq. (onestep) predicts each case without a free parameter, in most cases
before the simulation was run. The cause is a slowly decaying correlator of the two end qubits of the open chain;
it does not depend on n, its weight is 2^n, so at a fixed ratio L/n the excess of such a circuit grows with n. A
ring shows no slow circuit at the sizes tested, and the slowest n = 18 circuit drops from 3.03 to 1.002 +- 0.003
when one gate closes it into a ring.

## 1. Triage: where a referee is most likely to call the evidence thin

### 1.1 Fixed chaotic circuits: size, trend, and no per-circuit errors (Sec. IV A)
> At $L=n$ the excess has fallen to $4$-$10\%$, and at $L=2n$ it is gone: $V(D+1)=0.993\pm0.017$, $1.007\pm0.005$,
> $1.001\pm0.003$, $1.009\pm0.006$ and $1.013\pm0.008$ for $n=4$, $6$, $8$, $10$ and $12$.

- The last three values rise with n, and the evidence stops at D = 4096.
- The errors are standard errors over 12 circuits. No per-circuit statistical error is given, so a reader cannot
  tell a slow circuit from a fluctuation. With per-circuit errors (0.4% here) three circuits of twelve at n = 12
  (seeds 6, 8, 11), not one, lie more than three standard errors above the law at L = 2n (1.097, 1.020, 1.019,
  each +- 0.004). The paper says "At $n=10$ and $12$ one circuit in twelve approaches the law more slowly".
- The paper does not say why a circuit is slow, or whether slow circuits become rarer or more common with n. Its
  own Eq. (onestep) answers the first question (Sec. 3 below), and the answer to the second is unfavourable: on
  the open chain four of twelve circuits are slow at n = 16, one by 33%, and the excess of a slow circuit at fixed
  L/n grows with n.
- "At $L=n$ the excess has fallen to $4$-$10\%$" holds for n <= 10. At n = 12, which the paper does not give at
  this depth, the mean is 1.18 +- 0.07 (median 1.07, one circuit at 1.87).
- At small n single circuits deviate from the law beyond their statistical error at every depth, by a relative
  amount close to 1/D: the scatter between circuits beyond the statistical error is 6% to 7% at n = 4, 1.6% to 2.5%
  at n = 6, 0.3% to 0.5% at n = 8 (confirmed by runs ten times longer).
- The twelve circuits of different sizes are not independent draws: `floquet('haar', n, seed)` draws the
  first-layer gates first, so a given seed has the same gates on the bonds (0,1), (2,3), ... at every n.

Computation that answers it: this contribution (Secs. 2 and 3).

### 1.2 Clean matchgate plateau: ten gates and a heavy tail (Sec. V)
> Clean circuits at $L=2n$ sit at $1.36\pm0.14$, $1.35\pm0.09$ and $1.34\pm0.08$ for $n=8$, $16$ and $32$, and at
> $1.40\pm0.12$ for $n=64$ ($L=n$, eleven circuits). [...] Medians lie between $1.26$ and $1.34$, and at $L=2n$ two
> or three circuits in ten lie within $10\%$ of the law.

- In `v6/code/e3_fixed_match.py` the gate of a clean circuit is the first draw of `default_rng(seed)`. It does not
  depend on n or L, so these numbers come from the same ten gates at every size.
- With many gates (the unmodified script, L = 2n; 1000, 1000, 400 and 100 gates at n = 8, 16, 32 and 64) the median
  of V(N-1) is 1.16, 1.18, 1.17 and 1.18, not 1.26 to 1.34. The quartiles at n = 16 are 1.07 and 1.42. The fraction
  of gates within 10% of the law is 34%, 33%, 27% and 23%.
- The mean is 1.39 +- 0.03, 1.51 +- 0.06, 1.65 +- 0.16 and 1.58 +- 0.15. It is carried by rare gates: at n = 16 the
  top 1% of the gates hold 29% of the total excess and the largest value is 31. A Hill estimate of the tail exponent
  of the excess gives 1.2 to 1.4; if that tail continues, the variance of the excess does not exist and a standard
  error over ten gates is not meaningful. A mean of ten gates drawn at random from the 1000 has median 1.35 and a
  95% range of 1.12 to 3.71, so the paper's 1.35 +- 0.09 is a typical ten-gate mean with an error bar that is too
  small.
- "Their mean excess does not grow with $n$" is not established: the median does not grow, the mean may.

Computation that answers it: done here as a pilot (Sec. 5), a few hours on one core.

### 1.3 Hardware: the readout attribution has no independent check (Sec. VI A)
> The test has thus located a faulty readout on one physical qubit, and measured its asymmetry, from outcome counts
> alone.

- This is a one-parameter fit, and the signal sits in two of the eight one-point functions. The Scope section
  says it was not compared with a calibration, and Table I lists the calibration as a prediction.
- In an emulation of the measurement sequence with the gates removed (FakeKingston noise model, not the device),
  decay during the other qubits' measurements produces an asymmetry of the same sign that grows by about 0.6% per
  step. On the device the signal is seen only on qubit 74, which speaks for readout, but only a direct measurement
  separates the two.

Experiment that answers it: a calibration lookup that costs no device time, and one job of about 0.8 minutes
(Sec. 6).

### 1.4 Two sentences about prior work that the literature search contradicts
> ... which requires postselection or a classical simulation of the circuit, so far carried out for Clifford
> circuits. (abstract)
>
> The simulation is efficient for Clifford circuits, and so far these are the circuits to which the method has been
> applied. (Introduction)

- arXiv:2502.01735, Feng, Côté, Kourtis, Skinner, "Postselection-free experimental observation of the
  measurement-induced phase transition in circuits with universal gates": Haar-random tree circuits with weak
  measurements, classical decoding of linear cost, run on Quantinuum H1-1. Title and abstract checked through the
  arXiv API. Journal reference Commun. Phys. 9, 110 (2026) as reported by Crossref to the search agent; I did not
  open the journal page.
- arXiv:2511.05433, Zhang and Zhuang, "Anticoncentrated n-bit distribution from log(n) qubits": random unitaries
  interleaved with mid-circuit measurements on IBM devices, 200 bits from 20 qubits. Abstract checked. That the
  record is scored by cross entropy against a classical simulation comes from the search agent's reading of the
  full text and is not checked by me.
- `Zhang2025HDT` (holographic deep thermalization, Nat. Commun. 16, 6341) is in `refs.bib` but not cited. It is the
  closest work on repeated scramble-measure-reset cycles and has an IBM run. Nine other entries of `refs.bib` are
  also never cited (IppolitiHo2022, Pechukas1982, Cotler2018, XiaoOhtsukiKawabata2025, Fefferman2024, Hosur2016,
  CoverThomas, QianWang2025, Nietner2023).
- Other papers a referee may raise, found by the search agent (title, authors and abstract read through the arXiv
  API by the agent, not by me): arXiv:2609.12689 (Huang, Mok, Haug, Ho; outcome-conditioned Kraus maps, Born
  probability fluctuations, numerics for random and Floquet circuits), arXiv:2606.29042 (Wu, Tong, Mao, Zhang; exact
  Hilbert-space ergodicity from continuous monitoring), arXiv:2611.17322 (Mandal, Roy), arXiv:2610.10279 and
  arXiv:2610.01209 (Gaussian Scrooge ensembles for free fermions; candidates for the "generalized ensemble" of
  Sec. V), arXiv:1703.10773 (Benoist et al.; unique invariant measure of repeated-measurement chains).
- Nothing was found that states the Beta(m/2, m/2) law for the next-outcome bias, m = 2n - 2 for matchgates, the
  flip symmetry, or an analytic result for a fixed Floquet unitary with repeated single-site measurements.
- All works named in the task description exist as cited. The O'Donovan et al. abstract does not use the words
  "temporal deep thermalization"; the paper attributes that phrase to it in Sec. IV.
- Not done: PRX Quantum's own pages were not searched directly, no citation tracking, and almost no full texts
  were read.

### 1.5 Smaller items
- `v6/data`, n = 12, seeds 1 to 3: the stored values are not reproduced by the README command with default
  settings (differences 0.001 to 0.008, inside the statistical error). Seeds 4 to 12 are reproduced to 1e-13. With
  default settings for all twelve seeds the mean is 1.0125 +- 0.0081, against 1.013 +- 0.008 in the paper.
- The ZZ control job ran with the qubit line reversed (`meta.layout` [74, 75, 59, 55] against [55, 59, 75, 74] in
  the two main runs), so measurements 4 and 8 are on physical qubit 74 only in the main runs.

## 2. Results: fixed Haar brickwork circuits beyond n = 12

Same circuits and seeds (1 to 12) as the paper, 500 trajectories, max(300, 30 n) measurements, statistics from the
last two thirds. Full table: `data/summary_table.md`. Figure: `figs/fig_fixed_haar_vs_n.pdf`.

| n | D | L = 2n: V(D+1) | largest circuit | chi2 against 1 | L = 4n: V(D+1) | largest circuit | chi2 against 1 |
|---|---|---|---|---|---|---|---|
| 8 | 256 | 1.0008 +- 0.0028 | 1.018 | 51 / 12 | 1.0019 +- 0.0020 | 1.020 | 28 / 12 |
| 10 | 1024 | 1.0088 +- 0.0060 | 1.071 (seed 12) | 252 / 12 | 0.9990 +- 0.0012 | 1.008 | 9.7 / 12 |
| 12 | 4096 | 1.0125 +- 0.0081 | 1.097 (seed 6) | 547 / 12 | 1.0017 +- 0.0016 | 1.012 (seed 6) | 20.8 / 12 |
| 14 | 16384 | 1.0016 +- 0.0014 | 1.011 (seed 12) | 21.2 / 12 | 0.9996 +- 0.0009 | 1.005 | 7.9 / 12 |
| 16 | 65536 | 1.037 +- 0.027 (median 1.003) | 1.327 (seed 12) | 5632 / 12 | 0.9997 +- 0.0012 | 1.008 (seed 3) | 14.7 / 12 |
| 18 | 262144 | 1.18 +- 0.17 (median 1.003) | 3.026 (seed 3) | 73596 / 12 | 1.008 +- 0.008 (median 1.001) | 1.095 (seed 3) | 731 / 12 |

Twelve circuits per entry; errors are standard errors over circuits; chi2 is the sum over circuits of
((V(D+1) - 1) / statistical error)^2.

- Statistical error of one circuit: 0.0045 (n = 8) to 0.0036 (n = 16).
- n = 14: no circuit of seeds 1 to 12 is more than three standard errors from the law at either depth. Of 24
  further circuits (seeds 13 to 36, L = 2n) three are: 1.029, 1.079 and 1.241 (Sec. 3.4).
- n = 16, L = 2n: four of the twelve circuits lie above the law by 2.2%, 4.5%, 5.0% and 32.7% (seeds 8, 2, 6
  and 12; each +- 0.4%), the other eight are within 1.5 standard errors of it. Slow circuits do not stop at
  n = 12; n = 14 was a favourable draw of twelve. The mean over circuits is no longer a useful summary: it is
  carried by one circuit.
- n = 18, L = 2n, seeds 1 to 12 (single precision): 1.002, 1.017, 3.026, 1.001, 1.003, 1.014, 1.001, 1.117,
  1.004, 0.998, 1.001 and 1.004 (each +- 0.003 to 0.004, seed 3 +- 0.008). The one-step values written down
  beforehand (Sec. 3.1) are 1.001, 1.014, 2.99 +- 0.12, 1.000, 1.000, 1.014, 1.000, 1.121 +- 0.011, 1.000, 1.000,
  1.002 and 1.001. Four circuits are more than four standard errors above the law (seeds 2, 3, 6, 8), the other
  eight within 1.4. Seed 3 has three times the variance of the law after 36 periods of a Haar brickwork between
  measurements; its qubit 1 alone is at V(D+1) = 33.0 +- 0.1 (one-step 32.4) and qubit 2 at 5.3. In seed 8,
  qubit 1 is at 3.06 +- 0.03 (one-step 3.10).
- n = 18, L = 4n, seed 3 (run first because the formula singles it out): 1.095 +- 0.004, against 1.106 +- 0.008
  predicted. After 72 periods between measurements this circuit is still 27 standard errors above the law, with
  qubit 1 at 2.51 +- 0.03 and qubit 2 at 1.20 +- 0.02; its interior qubits are at 1.001 +- 0.004. The other
  eleven circuits at this depth are at 1.004, 0.997, 1.001, 1.002, 1.000, 1.005, 1.003, 1.001, 0.993, 0.995 and
  0.999 (each +- 0.003), all within 2.3 standard errors of the law, as predicted (chi2 12.9 for the eleven).
  Seeds 2, 6 and 8, which are slow at L = 2n, are among them.
- The same data resolved by the measured qubit (`by_position.py`, `figs/fig_by_position.pdf`; the runs store the
  bias of every step). The cyclic protocol measures qubit a = t mod n at step t.

  | n, L | qubits 3 <= a <= n-3: V(D+1), chi2 against 1 | largest circuit | qubits 1, 2, n-2, n-1: mean, largest circuit | largest single qubit |
  |---|---|---|---|---|
  | 12, 2n | 1.0006 +- 0.0015, 10.9 / 12 | 1.011 | 1.036, 1.28 | 2.09 +- 0.03 (seed 6, a = 1) |
  | 14, 2n | 0.9983 +- 0.0014, 6.5 / 12 | 1.005 | 1.007, 1.05 | 1.16 +- 0.02 (seed 6, a = 1) |
  | 14, 4n | 1.0005 +- 0.0014, 4.5 / 12 | 1.005 | 0.997, 1.01 | 1.04 +- 0.01 |
  | 16, 2n | 1.0001 +- 0.0012, 3.0 / 12 | 1.003 | 1.148, 2.31 | 6.21 +- 0.05 (seed 12, a = 1) |
  | 16, 4n | 0.9995 +- 0.0012, 15.2 / 12 | 1.007 | 0.998, 1.01 | 1.04 +- 0.02 |
  | 18, 2n | 1.0020 +- 0.0011, 12.5 / 12 | 1.007 (seed 2) | 1.81, 10.1 | 33.0 +- 0.1 (seed 3, a = 1) |
  | 18, 4n | 1.0000 +- 0.0011, 13.3 / 12 | 1.006 | 1.034, 1.42 | 2.51 +- 0.03 (seed 3, a = 1) |

  Errors here are statistical (from the scatter over trajectories). Away from the ends the law holds at L = 2n in
  every circuit, including the four slow ones at n = 16: the whole excess sits in the steps that measure a qubit
  next to an end of the chain. At n = 18 the excess of one circuit (seed 2) reaches the third qubit from the end,
  which the table counts as interior: a = 15 is at 1.066 +- 0.015 (one-step 1.03 +- 0.03), next to 1.08 at a = 16
  and 17. The affected region is two to three qubits wide and not strictly two. The chi2 values of the interior are on the low side for the first four rows (24.9
  for 48 circuits, probability 0.2% if the errors are right). The errors were therefore checked directly
  (`by_position.py`, last table): the interior samples are independent within a trajectory and between
  trajectories (variance of the trajectory means and of the time-step means 0.97 to 1.05 times the value for
  independent samples, each +- 0.01 to 0.04), and single qubits have pulls of unit width (rms 0.90 to 1.03). The
  twelve circuits at n = 16, L = 4n, which finished after this was noticed, scatter as expected (0.0049 against
  0.0043, chi2 15.2 / 12), which brings the total to 40.1 for 60 circuits (probability 2%). I take the low
  scatter as a fluctuation and do not use it as an error. At n = 8 and 10 the interior means of the circuits
  scatter more than the statistical error, as the whole-circuit values do (Sec. 1.1).
- L = n (paper: "the excess has fallen to 4-10%"): 1.045 +- 0.008, 1.096 +- 0.022 and 1.18 +- 0.07 at n = 8, 10
  and 12. Not simulated at n = 14 and 16 (dropped from the queue to make room for n = 18). The one-step formula
  gives values between 1.03 and 7.2 for the twelve circuits at n = 16, L = n (median 1.26).
- Fourth moment: E[x^4]/V^2 = 3.001 +- 0.003 (L = 2n) and 2.997 +- 0.004 (L = 4n) at n = 14. The Beta value is
  2.9996 and differs from the Gaussian value by 3.7e-4, ten times less than the error. As the paper says for
  n >= 10, the fourth moment is consistent with both. No fourth-moment test is claimed at the new sizes. In the
  slowest circuit at n = 16 the ratio is 3.78 +- 0.02. At its qubit 1 the bias has two peaks (E[x^4]/V^2 = 1.595
  there): it is the distribution of the law shifted by a fixed amount whose sign is set by the previous outcome,
  which is what a correlator c_1 means. A shift of that size gives 1.592 at the qubit and 3.784 for the circuit.
- I/I(m) equals V(D+1) to 6e-8 at n = 14 and carries no independent information there.
- Time windows: the two halves of the statistics window agree (second minus first: +0.004 +- 0.002 at L = 2n and
  -0.002 +- 0.002 at L = 4n for n = 14; at n = 16, L = 2n no circuit differs by more than 1.4 standard errors and
  the weighted mean difference is -0.004 +- 0.002; at n = 16, L = 4n none by more than 2.0 and the mean is
  +0.003 +- 0.002; at n = 18 the mean is +0.002 +- 0.002 at L = 2n and -0.001 +- 0.002 at L = 4n). Runs ten times
  longer at n = 8 and 10 reproduce the standard runs (difference of the twelve-circuit means between -0.003 and
  +0.001, each +- 0.002 or less) and are flat in time (last half minus first half within 0.001).
- n = 20 was not run. Estimate before the runs: twelve circuits at both depths cost 8.6e15 gate-amplitude updates,
  about 300 hours at the measured double-precision throughput of 7.8e9 per second. Estimate from the n = 18 runs
  (single precision, 8 threads, nothing else running: 45 minutes per circuit at L = 2n and 90 minutes at L = 4n):
  one n = 20 circuit takes about 3.7 hours at L = 2n and 7.4 hours at L = 4n, twelve circuits at both depths about
  130 hours, and the states need 4.2 GB. It is feasible on a GPU or a larger node, or on this machine in about six
  days, not before the deadline.

## 3. Why some circuits are slow, and what follows for larger n

This part was not in the brief. It came out of the n = 16 result and uses the paper's own formula.

**3.1 The paper's one-step formula predicts every slow circuit.** Eq. (onestep) of Sec. IV B,
V_1 (D+1) = (D+1)/(D+2) [1 + F + D c_1^2], is used in the paper for Hamiltonians only. `onestep.py` evaluates it
for each Floquet circuit with U = U_F^L, averaging F and c_1^2 over the n pairs of consecutively measured qubits,
without building a matrix (checked against dense matrices at n = 6, 8, 10: `python contrib/onestep.py check`).
There is no free parameter.

| n, L | circuits | chi2 of simulated V(D+1) against the law | against the one-step prediction | slowest circuit: simulated, predicted |
|---|---|---|---|---|
| 10, 2n | 112 | 765 | 135 | 1.071 +- 0.005, 1.068 |
| 10, 2n, runs of 3000 measurements | 13 | 2322 | 24 | |
| 10, 4n | 112 | 185 | 120 | 1.036 +- 0.005, 1.040 (seed 79, picked from the scan before it was simulated) |
| 12, n | 12 | 25964 | 14.7 | 1.866 +- 0.005, 1.845 |
| 12, 2n | 48 | 17140 | 41.9 | 1.857 +- 0.007, 1.859 (seed 42, predicted before it was simulated) |
| 12, 4n | 12 | 20.8 | 19.0 | 1.012 +- 0.004, 1.001 |
| 14, 2n | 36 | 3216 | 37.3 | 1.241 +- 0.005, 1.197 +- 0.019 (seed 30) |
| of these, seeds 13 to 36, predicted before they were simulated | 24 | 3195 | 28.1 | also 1.079 +- 0.004, 1.090 +- 0.008 (seed 22) and 1.029 +- 0.004, 1.034 +- 0.004 (seed 21) |
| 14, 4n | 15 | 12.3 | 13.0 | the three slow circuits of the row above at L = 4n: 1.002, 1.000 and 0.993 (each +- 0.004), predicted 1.000 |
| 16, 2n | 12 | 5632 | 9.6 | 1.327 +- 0.004, 1.323 +- 0.012 (seed 12) |
| 16, 2n, seed 67 (the slowest of 100 scanned circuits, predicted before it was simulated) | 1 | 3447 | 0.2 | 1.244 +- 0.004, 1.232 +- 0.027 |
| 16, 4n | 12 | 14.7 | 14.6 | 1.008 +- 0.004, 1.001 (seed 3); all twelve predicted within 0.001 of the law beforehand |
| 18, 2n | 12 | 73596 | 4.6 | 3.026 +- 0.008, 2.99 +- 0.12 (seed 3); 1.117 +- 0.004, 1.121 +- 0.011 (seed 8); all twelve predicted before they were simulated |
| 18, 4n | 12 | 731 | 14.1 | 1.095 +- 0.004, 1.106 +- 0.008 (seed 3); all twelve predicted before they were simulated |

The formula uses no simulated number. The n = 16 predictions at L = 2n were computed while those simulations
ran, some after their circuit had finished. Predictions that were committed before the corresponding simulation
existed: seed 79 at n = 10 (L = 4n), seed 42 at n = 12, seeds 13 to 36 at n = 14 (scan committed in 0d7524c at
07:33 on 9 December, simulations started at 08:42) and the same three slow circuits at L = 4n, seed 67 at n = 16
(scan committed in b23d29e at 11:48, simulation started at 13:07), the 14-qubit chain of 3.3, n = 16 at L = 4n
(all twelve within 0.001 of the law; commit 648d973) and n = 18. For n = 18, seeds 1 to 12, they are 1.001, 1.014, 2.99,
1.000, 1.000, 1.014, 1.000, 1.121, 1.000, 1.000, 1.002 and 1.001 at L = 2n, and at L = 4n all are within 0.002 of
the law except seed 3 at 1.106. Simulated: L = 2n, all twelve (Sec. 2; chi2 4.6 against these values), and
L = 4n, all twelve (Sec. 2; chi2 14.1 against these values).

At n = 8 the prediction removes most but not all of the scatter (chi2 188 to 41 and 72 to 30 for twelve circuits
in the long runs): what remains is of relative size 1/D. For one very slow circuit (n = 10, seed 79, L = 2n) the
formula gives 1.023 against 1.029 +- 0.001; the rest comes from the measurement before the last, as the paper
notes for SYK_4. Full table: `python contrib/onestep.py table`. Figure: `figs/fig_onestep.pdf`.

**3.2 The excess sits at the ends of the open chain.** The formula is a sum over measured qubits, and so is the
simulated variance, so the two can be compared qubit by qubit (table in Sec. 2, `figs/fig_by_position.pdf`):

| circuit (n = 16 unless stated, L = 2n) | qubit a | simulated V(D+1) at that qubit | one-step 1 + D c_a^2 |
|---|---|---|---|
| seed 12 | 1 | 6.21 +- 0.05 | 6.12 |
| seed 2 | 14, 15 | 1.22 +- 0.02, 1.45 +- 0.02 | 1.25, 1.48 |
| seed 6 | 15 | 1.62 +- 0.02 | 1.57 |
| seed 8 | 1, 2 | 1.30 +- 0.02, 1.06 +- 0.01 | 1.32, 1.09 |
| n = 18, seed 3 | 1, 2 | 33.0 +- 0.1, 5.35 +- 0.05 | 32.4, 5.49 |
| n = 18, seed 2 | 15, 16, 17 | 1.07, 1.08, 1.08 (each +- 0.015) | 1.03, 1.10, 1.11 |
| n = 18, seed 6 | 16, 17 | 1.14, 1.05 (each +- 0.015) | 1.08, 1.09 |
| n = 18, seed 8 | 1, 2 | 3.06 +- 0.03, 1.05 +- 0.015 | 3.10, 1.04 |

At n = 18 the per-qubit one-step values come from 1024 sampled basis states and carry errors of 0.03 to 0.05 at
the slow qubits of seeds 2 and 6 (their sum over the end qubits is better determined than its parts).

For the 192 single qubits of the twelve n = 16 circuits chi2 is 14455 against the law and 201 against the
one-step value. Among 700 scanned circuits (n = 10, 12, 14, 16) the 97 with D<c_1^2> above 1% at L = 2n all have their
largest pair within two sites of an end, and 84 have it at the end. The end qubits of the open brickwork meet one gate per
period, the others two. The term F is small next to D c_1^2: at L = 2n it is below 0.003 in 90% of the scanned
circuits (n = 10 to 14) and reaches 0.008 to 0.016 in the slowest ones; at L = 4n it is below 0.003 in all of
them.

**3.3 The end correlator is local, so the excess of a slow circuit grows with n at fixed L/n.** The squared
correlator of the end pair decays as r^L, with r fixed by the gates near that end, and it is multiplied by
D/n = 2^n/n. The excess at L = k n therefore changes by a factor 2 r^k per added qubit: it grows with n when
r > 2^(-1/k), which is 0.71 for L = 2n and 0.84 for L = 4n. Test: the gates of the slowest n = 12 circuit
(seed 6) were kept on qubits 0 to 11 and new Haar gates were added to the right (`onestep.py extend`,
`extendsim`). The last column is the edge model of 3.4, which uses the gates of the first eight sites only and
gives r = 0.86 for this end.

| qubits | c_1^2 of the end pair at L = 24 | L = 2n: one-step D<c_1^2> | L = 2n: simulated V(D+1) | L = 4n: one-step | L = 4n: simulated | edge model, 2n and 4n |
|---|---|---|---|---|---|---|
| 12 | 2.66e-4 | 0.092 | 1.097 +- 0.004 | 0.0026 | 1.012 +- 0.004 | 0.094, 0.0028 |
| 14 | 2.60e-4 | 0.152 +- 0.007 | 1.166 +- 0.004 | 0.0025 +- 0.0004 | 1.001 +- 0.004 | 0.171, 0.0029 |
| 16 | 2.61e-4 | 0.419 +- 0.017 | not simulated | 0.0027 +- 0.0007 | not simulated | 0.411, 0.0030 |
| 18 | 2.51e-4 | 0.600 +- 0.034 | not simulated | 0.0028 +- 0.0006 | not simulated | 0.660, 0.0032 |

More qubits at the far end leave the end correlator unchanged, and the excess at L = 2n rises from 10% to 17%
(simulated) and to 60% at 18 qubits (formula). At L = 4n this end is close to marginal and the excess stays near
0.3%. A circuit therefore reaches the law at a depth proportional to n with a coefficient that depends on the
circuit, L/n above ln 2 / ln(1/r) up to logarithmic terms, and no fixed ratio L/n is enough for every circuit.
The slowest end met so far (n = 18, seed 3) has r = 0.92 in the edge model, which puts the coefficient at 8. The
simulation agrees: its excess falls from 2.026 at L = 36 to 0.095 at L = 72, a factor 0.918 per period.

**3.4 How common slow circuits are.** Three estimates, from the most direct to the most extrapolated.

(i) Simulation, seeds 1 to 12: circuits more than 1% and three standard errors above the law at L = 2n: 1, 1, 3,
0, 4 and 4 of twelve at n = 8, 10, 12, 14, 16 and 18. At L = 4n: one at n = 8 (1.020 +- 0.004, which
the run ten times longer puts at 1.005 +- 0.001), none at n = 10 to 16, and one of twelve at n = 18
(seed 3, 1.095 +- 0.004). Seeds 13 to 112 at
n = 10, simulated at both depths: 12 of 100 are more than three standard errors above the law at L = 2n (three
above 1.03) and one at L = 4n (seed 79 at 1.036, the circuit the formula singles out); the other 99 give
0.9998 +- 0.0005 with chi2 115 / 99. Seeds 13 to 36 at n = 14, L = 2n: 3 of 24 (1.029, 1.079 and 1.241, each
+- 0.004 to 0.005), and all three are back on the law at L = 4n (1.002, 1.000, 0.993, each +- 0.004). The
paper's twelve seeds contain no slow circuit at n = 14; that is chance, the rate there is about one in eight as
at the neighbouring sizes.

(ii) One-step formula on the full chain, 200 further circuits per size (seeds 13 to 212; at n = 16 seeds 13 to
112; correlator from 1024 basis states or all of them; `python contrib/onestep.py scantable`). Excess
F + D<c_1^2>:

| n | circuits | L = 2n: above 1% | above 2% | above 3% | largest | L = 4n: above 1% | above 2% | largest |
|---|---|---|---|---|---|---|---|---|
| 10 | 200 | 14% | 4% | 2.5% | 0.11 | 1% | 0.5% | 0.041 |
| 12 | 200 | 20% | 12% | 9% | 0.86 | 1.5% | 0.5% | 0.029 |
| 14 | 200 | 15.5% | 11.5% | 9.5% | 0.98 | 0.5% | 0.5% | 0.022 |
| 16 | 100 | 15% | 9% | 6% | 0.23 | 0% | 0% | 0.0015 |

(iii) Edge model (`edge_mode.py`). The correlators of the pairs near an end are computed from the gates on the
first eight bonds alone, by evolving operators on eight sites and dropping what leaves them. This costs a second
per circuit at any n and has no 1/D floor. Checks: exact end correlators at n = 10 (`check`); the full-chain
values of (ii) circuit by circuit (of 25 circuits above 2% at n = 12 the model finds 25 and adds one; 21 of 24 at
n = 14; 12 of 13 at n = 16; ratio model/full chain 0.94 to 1.07 in the median); and the
circuits of the tables above (seed 12 at n = 16: 0.35 against 0.32 +- 0.01; seed 3 at n = 18: 2.05 and 0.099
against 1.99 +- 0.12 and 0.106 +- 0.008). Edge-model D<c_1^2> (the term F is left out) for the first 1000
circuits of the paper's ensemble at each size:

| n | L = 2n: above 1% | above 2% | above 5% | above 20% | L = 4n: above 1% | above 2% | above 5% |
|---|---|---|---|---|---|---|---|
| 10 | 12.1% | 6.9% | 3.9% | 0.2% | 0.7% | 0.3% | 0.1% |
| 12 | 14.6% | 10.4% | 5.9% | 0.8% | 1.1% | 0.5% | 0.3% |
| 14 | 16.9% | 13.0% | 6.5% | 2.7% | 1.5% | 0.8% | 0.5% |
| 16 | 18.3% | 13.5% | 8.1% | 2.9% | 1.2% | 0.8% | 0.7% |

The binomial error of an entry is about one percentage point or less. Left and right ends contribute equally
(6.7% and 6.8% of the circuits above 2% at n = 16).

For larger n the two ends are drawn independently from 3000 Haar-random ends (`edge_mode.py ensemble`; the
statistics of an end do not depend on n). At n = 10 to 16 this gives 6.0%, 7.9%, 10.0% and 12.4% above 2% at
L = 2n, a little below the 1000 circuits above (by up to 2.5 of their standard errors), and then:

| n | L = 2n: above 2% | above 20% | L = 4n: above 2% | above 20% |
|---|---|---|---|---|
| 18 | 15% | 5% | 1.6% | 0.3% |
| 20 | 17% | 7% | 1.9% | 0.4% |
| 24 | 22% | 11% | 2.1% | 1.3% |
| 32 | 31% | 20% | 3.5% | 2.3% |

The squared correlators near an end decay as r^L with a decay factor r that varies from end to end
(`figs/fig_slow_fraction.pdf`): r exceeds 0.84 in 6.8% +- 0.5% of the ends and 0.92 in 0.7% +- 0.1%, and the
largest of the 3000 is 0.945. By 3.3 the excess at L = 4n grows with n in the first group and the excess at
L = 8n in the second, that is in 13% and 1.3% of the circuits (two ends each). For L = 2n the threshold is 0.71
and 46% of the ends are above it, but decay factors below about 0.75 are not converged in the number of sites
kept, so this last number is an estimate only.

Reading: at L = 2n about one open-chain circuit in eight is more than 2% above the law at n = 12 to 16, and the
share of circuits far above it (20% or more) grows with n, from 0.2% at n = 10 to 3% at n = 16 and, by the model,
20% at n = 32. At L = 4n fewer than 1% are above 2% up to n = 16; the model puts this at 2% for n = 20 and 3.5%
for n = 32. No fixed ratio L/n brings every open-chain circuit to the law as n grows.

**3.5 A ring has no slow circuits at the sizes tested.** With one more Haar gate on the qubits (n-1, 0) in the
second layer, every qubit meets two gates per period (`onestep.py --ring`, `ringsim`). The clearest case is
seed 3 at n = 18: the open chain has three times the variance of the law at L = 2n, and the same gates with the
one closing gate give 1.002 +- 0.003.

| | open chain | ring |
|---|---|---|
| one-step excess at L = 2n, n = 10 (200 circuits): above 1%, largest | 14%, 0.11 | none, 0.0045 |
| n = 12 (200 circuits) | 20%, 0.86 | none, 0.0032 |
| n = 14 (200 and 100 circuits) | 15.5%, 0.98 | none, 0.0031 |
| n = 16 (100 and 60 circuits) | 15%, 0.23 | none, 0.0012 |
| simulated, seeds 1 to 12, L = 2n, n = 8: V(D+1), largest, chi2 against 1 | 1.0008 +- 0.0028, 1.018, 51.3 / 12 | 1.0001 +- 0.0017, 1.013, 20.5 / 12 |
| n = 10 | 1.0088 +- 0.0060, 1.071, 252 / 12 | 0.9986 +- 0.0018, 1.007, 21.7 / 12 |
| n = 12 | 1.0125 +- 0.0081, 1.097, 547 / 12 | 1.0017 +- 0.0011, 1.012, 12.9 / 12 |
| n = 14 | 1.0016 +- 0.0014, 1.011, 21.2 / 12 | 1.0007 +- 0.0013, 1.010, 15.6 / 12 |
| n = 16 | 1.037 +- 0.027, 1.327, 5632 / 12 | 1.0011 +- 0.0012, 1.010, 16.1 / 12 |
| n = 18, seed 3 alone (the slowest circuit met) | 3.026 +- 0.008 | 1.002 +- 0.003 (one-step value 1.0004, computed first) |
| simulated, L = 4n, n = 10 | 0.9990 +- 0.0012, 1.008, 9.7 / 12 | 0.9987 +- 0.0013, 1.005, 11.9 / 12 |
| n = 12 | 1.0017 +- 0.0016, 1.012, 20.8 / 12 | 1.0009 +- 0.0013, 1.008, 15.1 / 12 |

Of the 60 simulated rings at L = 2n, three are 2.8 to 3.1 standard errors above the law: seed 9 at n = 8
(1.013 +- 0.004, where deviations of relative size 1/D = 0.4% are expected), seed 1 at n = 12 (1.012 +- 0.004)
and seed 8 at n = 16 (1.010 +- 0.004). The one-step values of the last two are 1.0000 and 0.9996, so they were
rerun with independent trajectories (`ringsim --toff`): eight repeats of the n = 12 circuit give
1.0000 +- 0.0015 and three of the n = 16 circuit give 0.997 +- 0.002. Both were fluctuations. The one-step values
of the simulated rings are within 0.0025 of the law at n = 14 and within 0.001 at n = 16, seeds 1 to 12 (the
latter computed before the n = 16 rings were simulated; the error of the term F comes from four random states and
is itself uncertain by about 40%).

The ring simulation uses a second, simpler trajectory routine (`corr_kernel.c`), checked against the production
kernel on the open chain (identical probabilities) and against dense matrices for the ring at n = 6. A slow
region in the bulk of a ring is not excluded at larger n; in the open chain none of the 97 slow circuits of 3.2
has its largest pair more than two sites from an end.

## 4. Text for the paper

All numbers are final. The interior value at n = 18 is 1.8 standard errors above the law at L = 2n
(1.0000 +- 0.0011 at L = 4n); a third of that comes from the
third qubit from the end of seed 2 (Sec. 2).

**Sec. IV A, after "which we attribute to the finite depth."**

> We repeated the test at $n=14$, $16$ and $18$ with a gate-by-gate simulation of the state vector, keeping the
> seeds, the number of trajectories and the run length (Appendix F). At $L=2n$ the measurements of the qubits
> $3\le a\le n-3$ agree with the law, with $V(D+1)=0.9983\pm0.0014$, $1.0001\pm0.0012$ and $1.0020\pm0.0011$,
> while the measurement of a qubit next to an end of the open chain can lie far above it: up to $V(D+1)=33$ for
> one qubit of one circuit at $n=18$, which raises the average of that circuit to $3.03$.
> Equation~\eqref{eq:onestep} with $U=U_F^{L}$ predicts each of these excesses without a free parameter
> ($\chi^2=9.6$ for the twelve circuits at $n=16$, against $5632$ for the law): the correlator $c_1$ of the two
> qubits at an end, which meet one gate per period instead of two, decays at a rate set by the nearby gates, and
> its weight $Dc_1^2$ grows as $2^n$, so that the depth a circuit needs is proportional to $n$ with a coefficient
> that depends on the circuit. At $L=4n$ all twelve circuits agree with the law at $n=14$ and $16$
> ($0.9996\pm0.0009$ and $0.9997\pm0.0012$) and eleven of twelve at $n=18$, where the slowest is still at
> $1.095\pm0.004$ (predicted $1.106\pm0.008$), and when one more gate closes the chain into a ring, twelve
> circuits at each of $n=10$, $12$, $14$ and $16$ agree with the law already at $L=2n$ ($0.999\pm0.002$,
> $1.002\pm0.001$, $1.001\pm0.001$ and $1.001\pm0.001$), as does the slowest $n=18$ circuit
> ($1.002\pm0.003$ in place of $3.03$).

A number the authors may prefer for the second sentence, because the prediction came first: for 24 further
circuits at $n=14$ the formula was evaluated before the simulation, and $\chi^2$ is $28$ against it and $3195$
against the law (Sec. 3.1).

Existing sentences that this changes, for the authors to decide:
- Sec. IV A: "at $L=2n$ it is gone" holds for the mean over twelve circuits up to n = 14. At n = 16 the mean is
  1.037 +- 0.027 and four circuits are 2% to 33% above the law; at n = 18 the mean is 1.18 +- 0.17 and four
  circuits are above the law by 1.4%, 1.7%, 12% and a factor of three.
- Sec. IV A: "At $n=10$ and $12$ one circuit in twelve approaches the law more slowly" (three at n = 12 once
  per-circuit errors are known), and "which we attribute to the finite depth" (the excess sits in identified
  circuits, at identified qubits).
- Introduction: "A fixed chaotic Floquet circuit on $n\le12$ qubits follows the law once $2n$ brickwork periods
  separate the measurements" (true for the qubits away from the ends and for the typical circuit, not for every
  circuit, and less so as n grows).
- Sec. V: "for fixed chaotic circuits at $n\ge8$ the slowest circuit reaches its law within $2\%$ once $L=4n$"
  (true for the twelve seeds up to n = 16; seed 79 at n = 10 is at 1.036 +- 0.005 at L = 4n, and seed 3 at
  n = 18 is at 1.095 +- 0.004, as predicted, with the other eleven on the law). This sentence does not survive
  n = 18 and needs to change.
- Three ways to state the Floquet result that the data support: for the open chain with the variance resolved by
  measured qubit (`by_position.py` does this from the stored runs); for the open chain with the depth rule
  above and the fraction of slow circuits (Sec. 3.4); or for the ring (Sec. 3.5; `g1_circuits.floquet` would
  need the one extra gate; at L = 2n the twelve-circuit means at n = 10 and 12 move from 1.009 +- 0.006 and
  1.013 +- 0.008 to 0.999 +- 0.002 and 1.002 +- 0.001).

**Scope, "Fixed dynamics", replacing the sentence that begins "The Floquet evidence reaches".**

> The Floquet evidence reaches $n=18$ ($D=262\,144$) for the variance of the bias and the Hamiltonian evidence
> $N=22$; on an open chain the qubits next to the two ends approach the law more slowly than the others, at a
> depth proportional to $n$ with a coefficient that varies from circuit to circuit, and at $L=2n$ four circuits
> in twelve are still above the law at $n=16$ (by $2\%$ to $33\%$) and at $n=18$ (by $1.4\%$ to a factor of
> three, the last falling to $1.095$ at $L=4n$).

## 5. Matchgate note: the plateau follows the two-point sum of the circuit

This goes beyond the default task. It is alternative (a) of the brief, run as a pilot because it is cheap.

Finding. For any fixed matchgate circuit the record correlators $c_\ell=\mathbb{E}[s_ts_{t-\ell}]$ follow, with no
sampling, from the outcome-averaged single-particle dynamics (the function `corr_and_loss` of
`code/prxq/g2_twopoint_share.py`, which the paper applies to SYK_2). Appendix E says that
$s\equiv2(N-2)\sum_\ell c_\ell^2=1$ when the measured operator spreads evenly. For fixed local circuits s is not
one, and the sampled V(N-1) is a function of it:

| circuits | rank correlation (Spearman) of V(N-1) with s | with the inverse participation ratio |
|---|---|---|
| the paper's 177 stored circuits (clean and disordered, n = 8 to 64, L = n to 8n) | 0.989 (0.94 to 1.00 within each of the 18 settings) | 0.13 to 0.83 within a setting |
| clean, n = 8, L = 16, 1000 gates | 0.977 | 0.33 |
| clean, n = 16, L = 32, 1000 gates | 0.985 | 0.41 |
| clean, n = 32, L = 64, 400 gates | 0.990 | 0.32 |
| clean, n = 64, L = 128, 100 gates | 0.990 | 0.28 |

Clean and disordered circuits fall on one curve through the point (1, 1) (`figs/fig_matchgate_twopoint.pdf`). For
s < 3 (87% of the gates) V(N-1) = 0.62 + 0.40 s with an rms residual of 0.05.

What s does, computed exactly, without sampling (clean: 1000, 1000, 400, 400 and 100 gates; disordered: 400, 400,
400, 200 and 40 circuits):

| | n = 8 | n = 16 | n = 32 | n = 64 | n = 128 |
|---|---|---|---|---|---|
| clean, L = 2n: median s | 1.33 | 1.37 | 1.39 | 1.43 | 1.39 |
| clean, L = 2n: lower and upper quartile | 1.01, 2.00 | 1.14, 1.99 | 1.19, 2.04 | 1.22, 1.97 | 1.26, 2.17 |
| clean, L = 2n: fraction of gates with s < 1.1 | 32% | 21% | 10% | 6% | 1% |
| disordered, L = n: median s | 1.24 | 1.84 | 2.93 | 5.19 | 10.13 |

- Clean circuits: the distribution of s over gates is nearly independent of n, except that its lower edge moves
  away from one, so fewer gates sit at the law as n grows. For one given gate s is not a smooth function of size or
  depth (rank correlation of s between n = 16 and n = 32 for the same 400 gates: 0.70; between L = 2n and 4n at
  n = 16: 0.69). This is the "no self-averaging" of the paper, in a quantity that is computed exactly.
- Disordered circuits: the median of s grows close to linearly, s = 0.60 + 0.074 n over n = 8 to 128 (residuals of
  the fit below 0.14), in step with the paper's V(N-1) = 1.07, 1.36, 2.05, 3.59 at n = 8 to 64.

What it removes. The paper says "We have not derived the height of the plateau" and (Scope) that the proposed
causes "are consistent with the inverse participation ratios but are not derived". The data say more: the excess of
a fixed matchgate circuit is fixed by how far that circuit is from the two-point sum rule, an exact property of
its single-particle rotation, and the inverse participation ratio is a poor predictor of it.

Deliverable if the authors want it in the paper: one panel (V against s, existing figure), the table above, and two
sentences in Sec. V. Cost: one evaluation of s takes 2 s at n = 64 and 54 s at n = 128 on one core (measured). n = 256
was not run; by the measured scaling it is about 20 minutes per circuit with the present code.

Caveats. This is a correlation, not a derivation. V comes from the paper's short runs (8n measurements,
statistics after 3n, start in |0...0>). The fit coefficients are empirical and are not a prediction for s > 3.

## 6. Hardware proposal (nothing was submitted; emulator only)

Device noise bounds only V_dev >= F^2 V_mod, so no run can test the law. Two short runs close open ends of the
hardware sections. `hardware/A_ibm_kingston_2026-12-07_analysis.md` says "A runs 0.33 units each, C runs about 0.04
each". I read a unit as one minute of the monthly allowance (about 7 of 10 left), take 0.33 as the cost of a
64,000-shot job and scale with shots; both are assumptions.

1. No device time: the stored calibration at the time of the 256,000-shot job.

       python contrib/hw_readout_check.py calib --when 2026-12-07T16:59 --layout 55,59,75,74

   Prints P(0|1), P(1|0) and their difference for the four qubits. The paper predicts +1.35% on qubit 74.
   Not tested against the live service (no account here); the property names were checked on the FakeKingston
   snapshot. `--when` is passed as a naive datetime; check that the calibration time printed is 7 December.

2. About 0.8 units: direct readout check and experiment A in one job, on the qubits of 7 December.

       python hardware/validate.py
       python contrib/hw_readout_check.py emulate                          # optional dry run, a few minutes
       python contrib/hw_readout_check.py submit --layout 55,59,75,74 --shots 4000
       python contrib/hw_readout_check.py fetch contrib/data/hw/<file printed by submit>.json

   40 circuits, 160,000 shots: 8 single-qubit measurements of |0000> and |1111> (no waiting), the 16 basis states
   through the 8 cyclic measurements with the gates removed, and the 16 circuits of experiment A (48 CZ each). The
   layout is forced, so the three parts use the same qubits under the same calibration. Precision: 0.002 to 0.003
   on the direct asymmetry of each qubit, 0.004 on each mean outcome of experiment A.
   If the direct asymmetry of qubit 74 is near 1.35% and the others are near zero, the sentence of Sec. VI A stands
   with a calibration behind it. If the calibration has drifted since 7 December, the job still tests the method,
   because the mean outcomes of experiment A and the direct asymmetries are measured in the same job.
   To spend less first: `--shots 2000` (about 0.4 units, errors larger by 1.4).

3. About 0.15 units: record fidelity against depth at n = 12 (the paper has two periods only).

       python hardware/run_experiment.py submit C --backend ibm_kingston --n 12 --T 48 --periods 1 --ncirc 6 --shots 300
       python hardware/run_experiment.py submit C --backend ibm_kingston --n 12 --T 48 --periods 3 --ncirc 6 --shots 300
       python hardware/run_experiment.py submit C --backend ibm_kingston --n 12 --T 48 --periods 4 --ncirc 6 --shots 300
       python hardware/run_experiment.py fetch hardware/results/<file printed by each submit>.json

   These are the paper's own commands with one option changed. The paper attributes the plateau of F to the finite
   memory of the verifier. A depth scan says which errors set its height. The device gave a whole-run F of
   0.62 +- 0.03 at two periods (n = 12, 48 measurements). The FakeKingston noise model, run here with the same
   commands in `emulate` mode on a copy of `hardware/`, gives 0.67 +- 0.01, 0.67 +- 0.03, 0.55 +- 0.02 and
   0.47 +- 0.04 for 1, 2, 3 and 4 periods. If gate errors alone set F, it would fall as F(2)^(periods/2): 0.79,
   0.49 and 0.38 from 0.62. Check that the three jobs report the same physical qubits (the script chooses them);
   the two n = 12 jobs of 7 December did.

Total about 1 unit of the 7 available.

## 7. Limitations

1. Twelve simulated circuits per size and depth at n = 14, 16 and 18 (36 at n = 14, L = 2n). The fractions of
   slow circuits in Sec. 3.4 come from the one-step formula and the edge model, not from simulation. The formula
   is checked against 112 simulated circuits at n = 10, 48 at n = 12, 36 at n = 14, 13 at n = 16 and 12 at n = 18 (all at L = 2n).
2. The one-step formula is the leading correction, not an exact result. It leaves deviations of relative size 1/D
   (visible at n = 8) and, in very slow circuits, a contribution of the measurement before the last (0.006 of
   0.029 for the one case examined).
3. The statement that the needed depth is proportional to n rests on one circuit extended from 12 to 14 qubits by
   simulation (to 18 by the formula), on the locality of the end correlator, and on the edge model. The edge model
   keeps eight sites. For slow circuits it agrees with the full chain within about 25% (median ratio 0.93 to 1.03
   at L = 2n) and is low by up to 23% at L = 4n in the cases checked. Decay factors below about 0.75 are not
   converged in the number of sites, so the fraction of ends above the L = 2n threshold (0.71) is uncertain. All
   numbers for n > 18 are extrapolations of this model and no simulation stands behind them.
4. The ring is tested by the formula and by simulation of twelve circuits per size only at the sizes listed in
   Sec. 3.5, and by one circuit at n = 18 (five more were planned and stopped, because the side job slowed the main
   queue by a quarter). The ring gate comes from a separate random stream, and the measurement order is still 0, 1, ..., n-1.
   In a long ring a slow region could also occur in the bulk; none was seen, and no estimate of its rate was made.
5. The circuits of different sizes share first-layer gates for the same seed, so the sizes are not independent
   samples of the ensemble.
6. Only the variance of the bias is tested beyond n = 8. The fourth moment cannot separate the Beta law from a
   Gaussian of the same variance there, and I/I(m) repeats the variance.
7. Statistical error is 0.4% per circuit and 0.1% to 0.15% on a twelve-circuit mean. Deviations below that are not
   visible.
8. Runs last 30 n measurements. Stationarity is checked by comparing time windows inside each run, and by runs ten
   times longer at n = 8 and 10 only.
9. Haar-random two-qubit gates with cyclic measurements. No parity-conserving gates, Hamiltonians or other
   measurement schedules at the new sizes.
10. n = 18 runs in single precision. On identical trajectories single and double precision give identical records
    and biases that agree to within 2e-4 of their rms size (500 trajectories, full runs, at n = 12, 14 and 16). At
    n = 18 this was checked on 4 trajectories and 60 to 90 measurements at both depths only.
11. n = 20 was not run (Sec. 2).
12. At n >= 14 no independent program exists to compare with. The C kernel agrees with the numpy reference to 5e-16
    on a few trajectories at n = 14, 16 and 18, and with `e1_floquet.py` on full runs at n <= 12. The per-qubit
    agreement with the one-step formula (Sec. 3.2) is an independent check of the physics, not of every line.
13. No property of a single gate was found that predicts a slow circuit: neither the operator entanglement of the
    weakest gate nor the spectral radius of the single-qubit block of the end gate does. The correlator of the end
    region (several gates) is needed.
14. At n = 12 to 16 the scatter between circuits of V(D+1) at the interior qubits is smaller than the statistical
    error predicts (Sec. 2). The samples were checked to be independent, so this is taken as a fluctuation. The
    errors quoted are the larger, statistical ones.
15. The L = n runs at n = 14 and 16 were dropped. The production queue was stopped and restarted once (9 December,
    06:46) with a new order; no finished circuit was affected.
16. The matchgate note is a correlation from short runs. The hardware scripts ran on the emulator only, and the
    calibration lookup was not run at all.

## 8. Five questions a referee might ask about this contribution

The numbers are those of the sections above.

1. *Nothing else can simulate n >= 14. How do you know the program is right there?*
   It reproduces the paper's script circuit by circuit to 1e-13 up to n = 12, agrees with a separate numpy
   implementation to 5e-16 at n = 14 to 18, and its excess at each qubit matches an independent formula.
2. *Are the circuits far above the law at n = 16 and 18 real?*
   Yes: they are 4 to 270 standard errors out, steady in time, confined to the qubits nearest an end, and equal to
   what Eq. (onestep) gives with no free parameter; for 24 circuits at n = 14 and all twelve at n = 18 the
   prediction was made first (chi2 28 against 3195, and 4.6 against 73596).
3. *Why is a circuit slow, and does this go away at larger n?*
   The correlator of the two qubits at an open end decays slowly in some circuits and does not depend on n, while
   its weight is 2^n, so at fixed L/n the excess grows with n (one n = 18 circuit is at 3.03 at L = 2n and 1.095
   at L = 4n).
4. *With twelve circuits per size, how do you know how common slow circuits are?*
   The percentages come from the one-step formula and its edge version on 200 to 1000 circuits per size, checked
   against 221 simulated circuits; simulated circuits are quoted as counts only (4 of 12 at n = 16).
5. *What is tested at the new sizes, the Beta law or a variance?*
   Only the variance: there the fourth moments of the Beta law and of a Gaussian differ by less than the error
   (3.7e-4 against 3e-3 at n = 14), so no fourth-moment claim is made.

## 9. What was run, and what was not

Run on one Apple M4 Pro (12 cores, 24 GB), 8 and 9 December 2026:
- `reproduce_all.py --quick`: 12 of 12 checks pass, 23 s.
- `contrib/validate.py`: 9 of 9 pass. `contrib/onestep.py check`: passes. `contrib/edge_mode.py check`: passes.
- Unmodified `v6/code/e1_floquet.py` at n = 6, 8, 10, seeds 1 to 12 (`data/validation/`).
- Production (`run_production.sh`, `run_small_n.sh`): the table of Sec. 2, complete (queue finished 10 December,
  20:44 CET).
- `extra_checks.py` inputs: runs of 3000 measurements at n = 8 and 10; seeds 13 to 112 at n = 10, L = 2n and 4n;
  seeds 13 to 48 at n = 12, L = 2n; seeds 13 to 36 at n = 14, L = 2n; seeds 21, 22, 30 at n = 14, L = 4n and seed 67
  at n = 16, L = 2n (circuits the scan predicts to be slow at L = 2n).
- `by_position.py` on every run that stored its biases (n = 12, 14, 16; n = 8 and 10 rerun for this purpose).
- `onestep.py`: predictions for seeds 1 to 12 at n = 8 to 18, scans of seeds 13 to 212 (13 to 112 at n = 16), the
  extension test, ring circuits (scans to n = 16; simulations of seeds 1 to 12 at n = 8 to 16 for L = 2n and at
  n = 10, 12 for L = 4n; seed 3 at n = 18; repeats of two ring circuits with independent trajectories; Sec. 3).
- `edge_mode.py`: comparison with every scanned circuit, the first 1000 circuits of the ensemble at n = 10 to 16,
  and 3000 independent random ends.
- Unmodified `v6/code/e3_fixed_match.py` for clean circuits at L = 2n: 1000 gates at n = 8 and 16, 400 at n = 32,
  100 at n = 64; 400 gates at n = 16, L = 4n.
- Exact two-point sums for all of these and for the paper's stored circuits, plus circuits without sampling up to
  n = 128.
- `hw_readout_check.py emulate` and `run_experiment.py emulate C` at 1 to 4 periods (FakeKingston noise model).

Not run: any job on a device; `hw_readout_check.py calib`; n = 20; L = n at n = 14 and 16; parity-conserving or
Hamiltonian dynamics at the new sizes; `reproduce_all.py --full`; `hardware/validate.py`; the Lean proofs. The
paper's PDF was not rebuilt and `paper/record.tex` was not edited. No GPU was used (none on this machine).
