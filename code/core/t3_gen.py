# Test 3 data: monitored-record sequences from fastsyk Hamiltonians (any q), saved for order.py. args: N model seed nseq out
import sys, numpy as np, time
sys.path.insert(0, '.'); from fastsyk import *
N, model, seed, nseq, out = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
H = gue_ham(N, seed) if model == 'GUE' else syk_ham(N, int(model[3:]), seed); U = unitary(H, 0.5); UT = U.T.copy(); Bd = bdiag(N); Q = N//2; D = len(U)
toks = np.zeros((nseq, 96), np.uint8); pte = np.zeros((min(20000, nseq), 96), np.float32); r = np.random.default_rng(seed+100); t0 = time.time()
for lo in range(0, nseq, 10000):
    n = min(10000, nseq-lo); psi = r.normal(size=(n, D)) + 1j*r.normal(size=(n, D)); psi /= np.linalg.norm(psi, axis=1, keepdims=True); psi = psi.astype(np.complex64)
    for t in range(96):
        psi = psi@UT.astype(np.complex64); m = Bd[t % Q] > 0; pp = np.sum(np.abs(psi[:, m])**2, 1).clip(0, 1)
        o = r.random(n) < pp; toks[lo:lo+n, t] = o
        if lo+n > nseq-len(pte): pte[max(0, lo-(nseq-len(pte))):lo+n-(nseq-len(pte)), t] = pp[max(0, nseq-len(pte)-lo):]
        psi = np.where(o[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    print(lo, f"{time.time()-t0:.0f}s", flush=True)
np.savez(out, toks=toks, pte=pte)
