# Tests 1+2: exact linear (two-point) information and available information vs N, 5 disorder draws, SYK2/4/6 + GUE.
# args: N model seed  -> appends one JSON line to results_t12.jsonl
import sys, os, json, time, numpy as np
sys.path.insert(0, '.'); from fastsyk import *
N, model, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); dt = 0.5; t0 = time.time()
H = gue_ham(N, seed) if model == 'GUE' else syk_ham(N, int(model[3:4]), seed, nodiag=model.endswith('nd'))
U = unitary(H, dt); Bd = bdiag(N); Q = N//2
h, se = entropy_rate(U, Bd, nseq=4000 if N < 18 else 2000, seed=seed)
G = record_corr(U, Bd, 4*Q); lin = {L: linear_info(G, L, Q) for L in (Q, 2*Q, 4*Q)}
rec = dict(N=N, model=model, seed=seed, dt=dt, avail=1-h, avail_se=se, lin=lin, G=G.tolist(), sec=time.time()-t0)
open(f"results_t12_{os.environ.get('SYKNORM','ext')}.jsonl", 'a').write(json.dumps(rec)+'\n')
print(N, model, seed, f"avail {1-h:.4f} lin(4Q) {lin[4*Q]:.4f} share {lin[4*Q]/(1-h)*100:.1f}% [{time.time()-t0:.0f}s]", flush=True)
