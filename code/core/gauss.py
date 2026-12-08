# Free-fermion (SYK2) monitored dynamics via Majorana covariance M_ij = <i chi_i chi_j>, exact for Gaussian states.
# Couplings drawn exactly as fastsyk.syk_ham(N, 2, seed): H = sum_{i<j} i J_ij chi_i chi_j, sum J^2 = 1.
import numpy as np, itertools, os
def couplings(N, seed):
    r = np.random.default_rng(seed); A = np.zeros((N, N))
    for i, j in itertools.combinations(range(N), 2): A[i, j] = r.normal()
    A /= np.sqrt((A**2).sum())
    if os.environ.get('SYKNORM', 'ext') == 'ext': A *= np.sqrt(N/4)
    return A - A.T
def expm_antisym(A):
    w, V = np.linalg.eig(A); return np.real((V*np.exp(w))@np.linalg.inv(V))
def R_of(N, seed, dt): return expm_antisym(2*couplings(N, seed)*dt)     # chi(t) = R chi (Heisenberg)
def entropy_rate(R, nseq=2000, T=96, START=32, seed=1):
    N = len(R); Q = N//2; r = np.random.default_rng(seed); M = np.zeros((nseq, N, N)); hs = []
    for t in range(T):
        M = R@M@R.T            # Schrodinger update of <i chi chi>: <O>_{t+dt} = <U^dag O U> -> chi -> R chi
        a, b = 2*(t % Q), 2*(t % Q)+1; mab = M[:, a, b]; p = ((1+mab)/2).clip(0, 1)
        if t >= START: hs.append(-(p*np.log2(np.clip(p, 1e-12, 1))+(1-p)*np.log2(np.clip(1-p, 1e-12, 1))))
        s = np.where(r.random(nseq) < p, 1.0, -1.0); den = (1+s*mab)[:, None, None]
        Ma, Mb = M[:, a, :], M[:, b, :]
        M = M + s[:, None, None]*(-Ma[:, :, None]*Mb[:, None, :] + Mb[:, :, None]*Ma[:, None, :])/den
        M[:, [a, b], :] = 0; M[:, :, [a, b]] = 0; M[:, a, b] = s; M[:, b, a] = -s
    hs = np.array(hs).mean(0); return hs.mean(), hs.std()/np.sqrt(nseq)
def record_corr(R, L):
    N = len(R); Q = N//2; G = np.zeros((Q, L+1)); G[:, 0] = 1
    for a in range(Q):
        X = np.zeros((N, N)); X[2*a, 2*a+1] = 1; X[2*a+1, 2*a] = -1
        for l in range(1, L+1):
            X = R@X@R.T; c = (a+l) % Q; G[a, l] = X[2*c, 2*c+1]
            pr = np.zeros(N, bool); pr[[2*c, 2*c+1]] = True; X = X*(pr[:, None] == pr[None, :])
    return G
