# Free fermions at finite dt. One-step model: Gaussian-Haar covariance, projected by the last measurement (pair a'),
# rotated by R = exp(2 A dt), asked about pair a. With P the 2x2 block of R between the two pairs and w = det P,
#   V_1 = w^2 + (1 - |P|_F^2 + w^2)/(N - 3)      (exact for the model; equals 1/(N-1) on average for Haar R).
# Compared with the measured stationary V (exact Gaussian filter) and with V_k (k monitored steps after a Gaussian-Haar start).
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gauss import R_of
from r9_law_dt2 import free
def one_step(R):
    N = len(R); Q = N//2; out = []
    for t in range(Q):
        a, b = 2*t, 2*t+1; ap, bp = 2*((t-1) % Q), 2*((t-1) % Q)+1
        P = R[np.ix_([a, b], [ap, bp])]; w = np.linalg.det(P); out.append(w**2 + (1-np.sum(P**2)+w**2)/(N-3))
    return float(np.mean(out))
def vk(R, kmax=None, nseq=400, seed=5):
    """V at step k+1 after a Gaussian-Haar pure start and k monitored steps, averaged over starting phase."""
    N = len(R); Q = N//2; kmax = kmax or N; r = np.random.default_rng(seed); out = np.zeros(kmax+1)
    M0 = np.zeros((N, N))
    for a in range(Q): M0[2*a, 2*a+1] = 1; M0[2*a+1, 2*a] = -1
    for a0 in range(0, Q, max(1, Q//4)):
        O, Rq = np.linalg.qr(r.normal(size=(nseq, N, N))); O = O*np.sign(np.diagonal(Rq, axis1=1, axis2=2))[:, None, :]
        O[np.linalg.det(O) < 0, :, 0] *= -1; M = O@M0@np.transpose(O, (0, 2, 1))
        for k in range(kmax+1):
            M = R@M@R.T; a, b = 2*((a0+k) % Q), 2*((a0+k) % Q)+1; mab = M[:, a, b].clip(-1, 1); out[k] += np.mean(mab**2)
            p = (1+mab)/2; s = np.where(r.random(nseq) < p, 1.0, -1.0); den = (1+s*mab).clip(1e-12)[:, None, None]
            Ma, Mb = M[:, a, :].copy(), M[:, b, :].copy()
            M = M + s[:, None, None]*(-Ma[:, :, None]*Mb[:, None, :] + Mb[:, :, None]*Ma[:, None, :])/den
            M[:, [a, b], :] = 0; M[:, :, [a, b]] = 0; M[:, a, b] = s; M[:, b, a] = -s
    return (out/len(range(0, Q, max(1, Q//4)))*(N-1)).tolist()
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for N in [16, 32, 64]:
        for dt in [0.1, 0.25, 0.5, 1.0, 2.0]:
            ms, o1 = [], []
            for seed in range(1, 7):
                ms.append(free(N, seed, dt=dt, nseq=300 if N < 64 else 150)['V']*(N-1)); o1.append(one_step(R_of(N, seed, dt))*(N-1))
            rec = dict(N=N, dt=dt, measured=float(np.mean(ms)), measured_se=float(np.std(ms)/np.sqrt(6)), one_step=float(np.mean(o1)))
            if dt == 0.5: rec['Vk'] = [round(v, 3) for v in vk(R_of(N, 1, dt), kmax=min(N, 24))]
            out.write(json.dumps(rec)+'\n'); out.flush(); print(rec, flush=True)
