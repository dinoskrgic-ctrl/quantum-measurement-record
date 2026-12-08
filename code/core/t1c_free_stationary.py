# Free fermions (exact Gaussian) to large N: stationary I and V with long burn-in, plus exact linear R^2 from record_corr.
import sys, os, json, time, numpy as np
sys.path.insert(0, '.'); import gauss as G; from fastsyk import linear_info
def run(N, seed, T, nseq):
    R = G.R_of(N, seed, 0.5); Q = N//2; r = np.random.default_rng(seed+7); M = np.zeros((nseq, N, N)); I_t = np.zeros(T); V_t = np.zeros(T)
    for t in range(T):
        M = R@M@R.T; a, b = 2*(t % Q), 2*(t % Q)+1; mab = M[:, a, b]; p = ((1+mab)/2).clip(1e-12, 1-1e-12)
        I_t[t] = 1 + np.mean(p*np.log2(p)+(1-p)*np.log2(1-p)); V_t[t] = np.mean(mab**2)
        s = np.where(r.random(nseq) < p, 1.0, -1.0); den = (1+s*mab)[:, None, None]; Ma, Mb = M[:, a, :].copy(), M[:, b, :].copy()
        M = M + s[:, None, None]*(-Ma[:, :, None]*Mb[:, None, :] + Mb[:, :, None]*Ma[:, None, :])/den
        M[:, [a, b], :] = 0; M[:, :, [a, b]] = 0; M[:, a, b] = s; M[:, b, a] = -s
    h = T//2; Gc = G.record_corr(R, 4*Q); lin = linear_info(Gc, 4*Q, Q); R2 = 1-2**(-2*lin)
    return dict(N=N, seed=seed, T=T, I=I_t[h:].mean(), V=V_t[h:].mean(), I_early=I_t[32:96].mean(),
                drift=(I_t[h+h//2:].mean()-I_t[h:h+h//2].mean())/I_t[h:].mean(), lin=lin, R2=R2)
for N in [8, 12, 16, 24, 32, 48, 64, 96, 128]:
    for seed in range(1, 6):
        t0 = time.time(); Q = N//2; rec = run(N, seed, T=max(1200, 60*Q), nseq=400 if N <= 48 else 150); rec['sec'] = time.time()-t0
        open(f"results_t1c_{os.environ.get('SYKNORM','ext')}.jsonl", 'a').write(json.dumps(rec)+'\n')
        print(N, seed, f"I {rec['I']:.5f} (early {rec['I_early']:.5f}) V {rec['V']:.5f} R2/V {rec['R2']/rec['V']*100:.1f}% lin/I {rec['lin']/rec['I']*100:.1f}% drift {rec['drift']*100:+.1f}% [{rec['sec']:.0f}s]", flush=True)
