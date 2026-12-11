#!/usr/bin/env python3
"""Fixed Haar brickwork circuits with cyclic mid-circuit Z measurements, gate by gate (no 2^n x 2^n matrices).

    python contrib/run_floquet_sv.py N L DRAWS [options]

Same circuits (seed s = S0..DRAWS), same trajectories and same statistics as
    python -I v6/code/e1_floquet.py . haar N L DRAWS
and one JSON line per circuit with the same keys (fam, n, L, mode, seed, V_ratio, I_ratio, m4, m4_beta), followed by
additional keys: statistical errors from the scatter between trajectories (V_err, m4_err), V(D+1) in the first
(discarded), middle and last third of the run, V(D+1) per sweep over the chain (V_sweeps), and run parameters.

    python contrib/run_floquet_sv.py --estimate 14 16 18 20     # calibrate this machine and print runtimes
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import svsim

def calibrate(workers, dtype, n=14):
    """Measured throughput in two-qubit-gate amplitude updates per second (all threads)."""
    gates, n1 = svsim.haar_gates(n, 1); nseq, L, T = 20*workers, 6, 6; psi, u = svsim.e1_stream(n, 1, nseq, T)
    t = time.time(); svsim.run_c(psi, n, gates, n1, L, u, dtype=dtype, workers=workers); return nseq*2.0**n*(n-1)*L*T/(time.time()-t)

def estimate(ns, workers, nseq, draws):
    print('threads: %d; %d trajectories, max(300, 30n) measurements, %d circuits per point' % (workers, nseq, draws))
    for dtype in ('c128', 'c64'):
        rate = calibrate(workers, dtype); print('%s: %.2e gate-amplitude updates per second' % (dtype, rate))
        for n in ns:
            T = max(300, 30*n); row = '  n = %2d (state memory %.1f GB):' % (n, nseq*2.0**n*16/2**30)
            for mult in (2, 4):
                h = nseq*2.0**n*(n-1)*mult*n*T/rate/3600; row += '  L = %dn: %.2f h per circuit, %.1f h for %d;' % (mult, h, h*draws, draws)
            print(row)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('n', type=int, nargs='?'); ap.add_argument('L', type=int, nargs='?'); ap.add_argument('draws', type=int, nargs='?')
    ap.add_argument('--estimate', type=int, nargs='+', metavar='N', help='print runtime estimates for these n and exit')
    ap.add_argument('--s0', type=int, default=1, help='first seed (default 1)')
    ap.add_argument('--nseq', type=int, default=500, help='trajectories (default 500)')
    ap.add_argument('--T', type=int, default=None, help='measurements (default max(300, 30 n))')
    ap.add_argument('--toff', type=int, default=1000, help='trajectory-seed offset (default 1000, as e1_floquet.py)')
    ap.add_argument('--dtype', choices=['c128', 'c64'], default='c128', help='working precision of the state (default c128)')
    ap.add_argument('--backend', choices=['auto', 'c', 'numpy'], default='auto')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2), help='threads (default: all cores but two)')
    ap.add_argument('--out', help='append the JSON lines to this file and skip circuits already in it')
    ap.add_argument('--raw', help='directory for the raw biases x (nseq, T) of every circuit, float32 .npy')
    a = ap.parse_args()
    if a.estimate: return estimate(a.estimate, a.workers, a.nseq, 12)
    if a.n is None or a.L is None or a.draws is None: ap.error('n, L and draws are required')
    T = a.T or max(300, 30*a.n); done = set()
    if a.out and os.path.exists(a.out):
        for l in open(a.out):
            if l.strip().startswith('{'):
                r = json.loads(l); done.add((r['n'], r['L'], r['seed'], r.get('nseq'), r.get('T'), r.get('toff'), r.get('dtype')))
    for s in range(a.s0, a.draws+1):
        if (a.n, a.L, s, a.nseq, T, a.toff, a.dtype) in done: continue
        res, P = svsim.simulate(a.n, a.L, s, nseq=a.nseq, T=T, toff=a.toff, backend=a.backend, dtype=a.dtype, workers=a.workers, return_p=True)
        line = json.dumps(res); print(line, flush=True)
        if a.out:
            with open(a.out, 'a') as f: f.write(line + '\n')
        if a.raw:
            os.makedirs(a.raw, exist_ok=True)
            np.save(os.path.join(a.raw, 'x_haar_n%d_L%d_s%d_%s_toff%d.npy' % (a.n, a.L, s, a.dtype, a.toff)), (2*P - 1).astype(np.float32))

if __name__ == '__main__': main()
