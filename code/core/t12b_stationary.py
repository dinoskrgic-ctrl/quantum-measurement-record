# Stationary available information with long burn-in (fixes the short-history bias found in burnin_check.py).
# Pure-start trajectories (record distribution identical to I/D start; late-time filter converges to the record-only one,
# verified at N = 8, 12). Reports I = 1 - <H2(p)> and V = <(2p-1)^2> over the second half, plus first-vs-second-half drift.
import sys, os, json, time, numpy as np
sys.path.insert(0, '.'); from fastsyk import *
N, model, seed, T, nseq = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); t0 = time.time()
H = gue_ham(N, seed) if model == 'GUE' else syk_ham(N, int(model[3:4]), seed, nodiag=model.endswith('nd')); U = unitary(H, 0.5); Bd = bdiag(N); Q = N//2; D = len(U)
r = np.random.default_rng(seed+7); UT = U.T.copy().astype(np.complex64); psi = (r.normal(size=(nseq, D)) + 1j*r.normal(size=(nseq, D))).astype(np.complex64)
psi /= np.linalg.norm(psi, axis=1, keepdims=True); I_t = np.zeros(T); V_t = np.zeros(T); masks = [b > 0 for b in Bd]
for t in range(T):
    psi = psi@UT; m = masks[t % Q]; p = np.sum(np.abs(psi[:, m])**2, 1).astype(np.float64).clip(1e-12, 1-1e-12)
    I_t[t] = 1 + np.mean(p*np.log2(p)+(1-p)*np.log2(1-p)); V_t[t] = np.mean((2*p-1)**2)
    o = r.random(nseq) < p; psi = np.where(o[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
h = T//2; q1, q2 = I_t[h:h+h//2].mean(), I_t[h+h//2:].mean()
blk = I_t[h:].reshape(-1, max(1, Q)).mean(1) if (T-h) % Q == 0 else I_t[h:]
rec = dict(N=N, model=model, seed=seed, T=T, nseq=nseq, I=I_t[h:].mean(), I_se=I_t[h:].std()/np.sqrt(nseq*(T-h)/Q), V=V_t[h:].mean(),
           I_early=I_t[32:96].mean(), drift=(q2-q1)/I_t[h:].mean(), sec=time.time()-t0)
open(f"results_t12b_{os.environ.get('SYKNORM','ext')}.jsonl", 'a').write(json.dumps(rec)+'\n')
print(N, model, seed, f"I_stat {rec['I']:.5f} (early {rec['I_early']:.5f}) V {rec['V']:.5f} drift {rec['drift']*100:+.1f}% [{rec['sec']:.0f}s]", flush=True)
