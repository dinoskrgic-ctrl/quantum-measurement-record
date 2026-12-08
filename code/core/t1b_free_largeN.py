# Test 1b: free fermions (SYK2) to large N with exact Gaussian simulation: available information and linear share.
import sys, os, json, time, numpy as np
sys.path.insert(0, '.'); import gauss as G; from fastsyk import linear_info
for N in [8, 12, 16, 24, 32, 48, 64, 96, 128]:
    for seed in range(1, 6):
        t0 = time.time(); R = G.R_of(N, seed, 0.5); Q = N//2
        h, se = G.entropy_rate(R, nseq=8000 if N <= 64 else 4000, seed=seed)
        Gc = G.record_corr(R, 4*Q); lin = {L: linear_info(Gc, L, Q) for L in (Q, 2*Q, 4*Q)}
        rec = dict(N=N, model='SYK2-gauss', seed=seed, avail=1-h, avail_se=se, lin=lin, sec=time.time()-t0)
        open(f"results_t1b_{os.environ.get('SYKNORM','ext')}.jsonl", 'a').write(json.dumps(rec)+'\n')
        print(N, seed, f"avail {1-h:.5f}±{se:.5f} lin {lin[4*Q]:.5f} share {lin[4*Q]/(1-h)*100:.1f}% (L=Q {lin[Q]/(1-h)*100:.1f}%) [{time.time()-t0:.0f}s]", flush=True)
