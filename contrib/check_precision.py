#!/usr/bin/env python3
"""Single against double precision on identical trajectories (same circuit, initial states and random numbers).

    python contrib/check_precision.py 18 36 4 90        # n, L, trajectories, measurements; optional: seed, workers

Used for n = 18, where full double-precision runs were not made. Appends one JSON line to
data/validation/precision_short_runs.jsonl.
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import svsim
n, L, nseq, T = (int(a) for a in sys.argv[1:5]); seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1; workers = int(sys.argv[6]) if len(sys.argv) > 6 else 2
gates, n1 = svsim.haar_gates(n, seed); psi, u = svsim.e1_stream(n, seed, nseq, T); P = {}
for dtype in ('c128', 'c64'):
    t = time.time(); P[dtype] = svsim.run_c(psi.copy(), n, gates, n1, L, u, dtype=dtype, workers=workers); print('%s: %.0f s' % (dtype, time.time() - t), flush=True)
assert P['c128'].shape == (nseq, T) and u.shape == (T, nseq), (P['c128'].shape, u.shape)          # probabilities: trajectory, step; uniforms: step, trajectory
x, y = 2*P['c128'] - 1, 2*P['c64'] - 1; same = np.array_equal(u.T < P['c128'].clip(1e-13, 1 - 1e-13), u.T < P['c64'].clip(1e-13, 1 - 1e-13))
thirds = [float(np.sqrt(np.mean((x - y)[:, k*T//3:(k + 1)*T//3]**2))) for k in range(3)]
r = dict(n=n, L=L, seed=seed, trajectories=nseq, T=T, identical_outcomes=bool(same), max_dx=float(abs(x - y).max()), rms_dx=float(np.sqrt(np.mean((x - y)**2))), rms_x=float(np.sqrt(np.mean(x**2))), rms_dx_thirds=thirds,
         V_c128=float(np.mean(x**2)*(2**n + 1)), V_c64=float(np.mean(y**2)*(2**n + 1)))
print('n = %d, L = %d, %d trajectories, %d measurements: identical outcomes: %s; max |dx| = %.1e, rms dx = %.1e, rms x = %.1e; rms dx in thirds of the run: %s; V(D+1) over all steps: %.6f (double), %.6f (single)'
      % (n, L, nseq, T, same, r['max_dx'], r['rms_dx'], r['rms_x'], ' '.join('%.1e' % v for v in thirds), r['V_c128'], r['V_c64']))
os.makedirs(os.path.join(HERE, 'data', 'validation'), exist_ok=True)
with open(os.path.join(HERE, 'data', 'validation', 'precision_short_runs.jsonl'), 'a') as f: f.write(json.dumps(r) + '\n')
