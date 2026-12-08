# Law at dt = 2 for the main figure: fixed Hamiltonians (GUE, SYK4, SYK6; state vector, even-sector start) and fixed
# quadratic H (SYK2; exact Gaussian covariance filter, pure product start). Output: V and I per run, to compare with
# V = 1/(m+1) and the Beta law I(m), m = D/2 (chaotic, parity sector) or N-2 (free).
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r1_robust import run
from gauss import R_of
def free(N, seed, dt=2.0, nseq=400, T=None):
    R = R_of(N, seed, dt); Q = N//2; T = T or 12*N; r = np.random.default_rng(seed+77); M = np.zeros((nseq, N, N)); Vs, Is = [], []
    for a in range(Q): M[:, 2*a, 2*a+1] = 1; M[:, 2*a+1, 2*a] = -1
    for t in range(T):
        M = R@M@R.T; a, b = 2*(t % Q), 2*(t % Q)+1; mab = M[:, a, b].clip(-1, 1); p = ((1+mab)/2).clip(1e-15, 1-1e-15)
        if t >= T//2: Vs.append(np.mean(mab**2)); Is.append(np.mean(1+p*np.log2(p)+(1-p)*np.log2(1-p)))
        s = np.where(r.random(nseq) < p, 1.0, -1.0); den = (1+s*mab)[:, None, None]; Ma, Mb = M[:, a, :].copy(), M[:, b, :].copy()
        M = M + s[:, None, None]*(-Ma[:, :, None]*Mb[:, None, :] + Mb[:, :, None]*Ma[:, None, :])/den
        M[:, [a, b], :] = 0; M[:, :, [a, b]] = 0; M[:, a, b] = s; M[:, b, a] = -s
    return dict(N=N, model='SYK2', seed=seed, dt=dt, V=float(np.mean(Vs)), I=float(np.mean(Is)), m=N-2)
if __name__ == '__main__':
    part = sys.argv[1]; out = open(sys.argv[2], 'a')
    if part == 'free':
        for N in [8, 12, 16, 24, 32, 48, 64, 96, 128]:
            for seed in range(1, 7):
                rec = free(N, seed, nseq=400 if N <= 64 else 150); out.write(json.dumps(rec)+'\n'); out.flush()
    else:
        jobs = []
        if part == 'syk6':
            jobs = [(N, 'SYK6', s) for N in [8, 10, 12, 14, 16] for s in (1, 2, 3)] + [(18, 'SYK6', 1), (18, 'SYK6', 2), (20, 'SYK6', 1)]
        if part == 'main':   # GUE, SYK4, SYK6 with matched statistics for the collapse figure
            jobs = [(N, mdl, s) for N in [12, 14, 16, 18] for mdl in ['GUE', 'SYK4', 'SYK6'] for s in (11, 12, 13, 14)]
            jobs += [(20, mdl, s) for mdl in ['GUE', 'SYK4', 'SYK6'] for s in (11, 12)] + [(22, mdl, 11) for mdl in ['GUE', 'SYK4', 'SYK6']]
        if part == 'small':
            jobs = [(N, mdl, s) for N in [8, 10] for mdl in ['GUE', 'SYK4'] for s in (1, 2, 3)]
        for N, mdl, s in jobs:
            D = 2**(N//2); t0 = time.time()
            r_ = run(N, mdl, s, dt=2.0, T=1500 if N < 18 else (1200 if N < 20 else 800), nseq=400 if N <= 16 else (200 if N < 20 else (120 if N < 22 else 60)))
            V = r_['V_over_eta2pred']*2/(D+2); I = r_['I2ln2_over_V']*V/(2*np.log(2))
            out.write(json.dumps(dict(N=N, model=mdl, seed=s, dt=2.0, V=V, I=I, m=D//2, sec=round(time.time()-t0, 1)))+'\n'); out.flush()
