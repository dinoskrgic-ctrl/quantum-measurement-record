#!/usr/bin/env python3
"""Checks of the gate-by-gate simulator against the paper's own code and data.

    python contrib/validate.py            # about one minute
    python contrib/validate.py --full     # adds n = 10 against e1_floquet.py (several minutes)

1. haar_gates(n, s) multiplies out to exactly the matrix of g1_circuits.floquet('haar', n, s).
2. The random stream is the one of e1_floquet.run.
3. C kernel against the numpy reference on identical trajectories, with and without cache blocking, even and odd n.
4. End to end against the unmodified v6/code/e1_floquet.py, run as a subprocess with identical seeds: every
   per-circuit V(D+1), I/I(m) and fourth moment must agree far inside the statistical error (they agree to 1e-12
   because both programs follow the same trajectories).
5. Against the per-circuit values stored in v6/data (n = 8, 10, 12, every depth available), and the numbers quoted
   in the paper for L = 2n: 1.001 +- 0.003 (n = 8) and 1.009 +- 0.006 (n = 10).
6. Single precision against double precision on identical trajectories (the n = 18 production runs use it).
"""
import json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'code', 'prxq'))
import svsim
from g1_circuits import floquet
jl = lambda p: [json.loads(l) for l in open(p) if l.strip().startswith('{')]
ok_all = []
def check(name, ok, detail):
    ok_all.append(bool(ok)); print('%s | %-58s | %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)
def ms(v): v = np.asarray(v, float); return v.mean(), v.std(ddof=1)/np.sqrt(len(v))

# 1 ------------------------------------------------------------------
d = 0
for n in (4, 6, 7):
    for s in (1, 5):
        gates, n1 = svsim.haar_gates(n, s); U = np.eye(2**n, dtype=complex)
        for i, G in gates: U = np.kron(np.kron(np.eye(2**i), G), np.eye(2**(n-i-2)))@U
        d = max(d, abs(U - floquet('haar', n, s)[0]).max())
check('gates multiply out to g1_circuits.floquet', d < 1e-13, 'max difference %.1e (n = 4, 6, 7)' % d)

# 2 ------------------------------------------------------------------
r = np.random.default_rng(1003); a = r.normal(size=(5, 16)) + 1j*r.normal(size=(5, 16)); a /= np.linalg.norm(a, axis=1, keepdims=True); us = np.array([r.random(5) for _ in range(7)])
psi, u = svsim.e1_stream(4, 3, 5, 7)
check('random stream of e1_floquet.run', np.array_equal(psi, a) and np.array_equal(u, us), 'initial states and uniforms identical')

# 3 ------------------------------------------------------------------
if svsim.have_c():
    d = 0
    for n in (5, 6, 9, 10):
        for kb in (0, 1, 3, n-2):
            for site in (-1, 2):
                gates, n1 = svsim.haar_gates(n, 2); psi, u = svsim.e1_stream(n, 2, 6, 3*n)
                Pn, fn = svsim.run_numpy(psi, n, gates, 3, u, site=site); pc = psi.copy(); Pc = svsim.run_c(pc, n, gates, n1, 3, u, site=site, kb=kb, workers=2)
                d = max(d, abs(Pn - Pc).max(), abs(fn - pc).max())
    check('C kernel = numpy reference (probabilities, final states)', d < 1e-11, 'max difference %.1e over n = 5, 6, 9, 10, four block sizes, two protocols' % d)
else: check('C kernel available', False, 'no C compiler found; the numpy back end will be used (slow)')

# 4 ------------------------------------------------------------------
def e1(n, L, draws):
    out = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'v6', 'code', 'e1_floquet.py'), ROOT, 'haar', str(n), str(L), str(draws)], capture_output=True, text=True, check=True).stdout
    return {r['seed']: r for r in (json.loads(l) for l in out.splitlines() if l.startswith('{'))}
mine = {}
for n, L, draws in [(6, 12, 12), (8, 16, 12)] + ([(10, 20, 12)] if '--full' in sys.argv else []):
    ref = e1(n, L, draws); mine[(n, L)] = {s: svsim.simulate(n, L, s) for s in range(1, draws+1)}
    dv = max(abs(mine[(n, L)][s][k] - ref[s][k]) for s in ref for k in ('V_ratio', 'I_ratio', 'm4')); se = np.mean([mine[(n, L)][s]['V_err'] for s in ref])
    check('e1_floquet.py, n = %d, L = %d, seeds 1-%d' % (n, L, draws), dv < 1e-9, 'max |difference| %.1e in V(D+1), I/I(m), m4; statistical error of V(D+1) %.4f' % (dv, se))
    if svsim.have_c() and n == 6:
        nb = {s: svsim.simulate(n, L, s, backend='numpy') for s in (1, 2)}
        check('numpy back end end to end, n = 6', max(abs(nb[s]['V_ratio'] - ref[s]['V_ratio']) for s in nb) < 1e-9, 'same values')

# 5 ------------------------------------------------------------------
stored = [r for f in ('fixed_dynamics_2026-12-07.jsonl', 'fixed_haar_n12_2026-12-08.jsonl') for r in jl(os.path.join(ROOT, 'v6', 'data', f)) if r.get('fam') == 'haar' and r.get('mode') == 'cyc']
for n, L in [(8, 16)] + ([(10, 20)] if '--full' in sys.argv else []):
    st = {r['seed']: r['V_ratio'] for r in stored if r['n'] == n and r['L'] == L}; v = [mine[(n, L)][s]['V_ratio'] for s in sorted(st)]
    dv = max(abs(mine[(n, L)][s]['V_ratio'] - st[s]) for s in st); m, e = ms(v); paper = {8: (1.001, 0.003), 10: (1.009, 0.006)}[n]
    check('v6/data and paper value, n = %d, L = %d' % (n, L), dv < 1e-9 and abs(m - paper[0]) < 6e-4 and abs(e - paper[1]) < 6e-4, 'stored per-circuit values reproduced to %.1e; mean %.4f +- %.4f (paper %.3f +- %.3f)' % ((dv, m, e) + paper))
prod = os.path.join(HERE, 'data', 'fixed_haar_gatewise_2026-12-09.jsonl')
if os.path.exists(prod):
    st = {r['seed']: r['V_ratio'] for r in stored if r['n'] == 12 and r['L'] == 24 and r['seed'] >= 4}; new = {r['seed']: r['V_ratio'] for r in jl(prod) if r['n'] == 12 and r['L'] == 24 and r['dtype'] == 'c128'}
    com = sorted(set(st) & set(new))
    if com: dv = max(abs(st[s] - new[s]) for s in com); check('v6/data, n = 12, L = 24, seeds %d-%d (production file)' % (com[0], com[-1]), dv < 1e-9, 'stored per-circuit values reproduced to %.1e' % dv)

# 6 ------------------------------------------------------------------
if svsim.have_c():
    n, L, s = 12, 6, 1; a, Pa = svsim.simulate(n, L, s, nseq=40, T=120, return_p=True); b, Pb = svsim.simulate(n, L, s, nseq=40, T=120, dtype='c64', return_p=True)
    xa, xb = 2*Pa - 1, 2*Pb - 1; same = np.all(np.abs(xa - xb) < 1e-3*np.sqrt(np.mean(xa**2)), axis=1)
    check('single precision on identical trajectories, n = 12', same.sum() >= 38 and abs(a['V_ratio'] - b['V_ratio']) < 2e-3,
          '%d of 40 trajectories identical records; max |dx| on them %.1e (rms x = %.1e); V(D+1) %.5f against %.5f' % (same.sum(), np.abs(xa - xb)[same].max(), np.sqrt(np.mean(xa**2)), b['V_ratio'], a['V_ratio']))

print('\n%d of %d checks passed' % (sum(ok_all), len(ok_all))); sys.exit(0 if all(ok_all) else 1)
