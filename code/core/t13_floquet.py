# Discriminating test for the SYK4 excess over parity-sector Haar (V/V_sector rises 1.37 -> 1.52, N = 16 -> 22).
# Floquet: alternate two independent Hamiltonians of the same model each step. This kills energy conservation
# but keeps coupling-independent (antiunitary / particle-hole) symmetries. Excess survives -> symmetry; vanishes -> energy mode.
import sys, os, json, time, numpy as np
sys.path.insert(0, '.'); from fastsyk import *
N, model, seed, T, nseq = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); t0 = time.time()
mk = (lambda s: gue_ham(N, s)) if model == 'GUE' else (lambda s: syk_ham(N, int(model[3:4]), s))
Us = [unitary(mk(seed), 0.5), unitary(mk(seed+1000), 0.5)]; Bd = bdiag(N); Q = N//2; D = len(Us[0])
UTs = [u.T.copy().astype(np.complex64) for u in Us]; r = np.random.default_rng(seed+7)
psi = (r.normal(size=(nseq, D)) + 1j*r.normal(size=(nseq, D))).astype(np.complex64); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
I_t = np.zeros(T); V_t = np.zeros(T); masks = [b > 0 for b in Bd]
for t in range(T):
    psi = psi@UTs[t % 2]; m = masks[t % Q]; p = np.sum(np.abs(psi[:, m])**2, 1).astype(np.float64).clip(1e-12, 1-1e-12)
    I_t[t] = 1 + np.mean(p*np.log2(p)+(1-p)*np.log2(1-p)); V_t[t] = np.mean((2*p-1)**2)
    o = r.random(nseq) < p; psi = np.where(o[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
h = T//2; q1, q2 = I_t[h:h+h//2].mean(), I_t[h+h//2:].mean()
rec = dict(N=N, model=model+'F', seed=seed, T=T, nseq=nseq, I=I_t[h:].mean(), V=V_t[h:].mean(), drift=(q2-q1)/I_t[h:].mean(),
           Vsector_ratio=V_t[h:].mean()*(D+2)/2, sec=time.time()-t0)
open("results_t13_floquet.jsonl", 'a').write(json.dumps(rec)+'\n')
print(N, model+'F', seed, f"V/Vsec {rec['Vsector_ratio']:.3f} I {rec['I']:.5f} drift {rec['drift']*100:+.1f}% [{rec['sec']:.0f}s]", flush=True)
