# Is the two-point sum rule  sum_l c_l^2 = 4/D^2  (parity-conserving chaotic dynamics) exact for random steps, and why did
# fixed GUE Hamiltonians at N = 14, 16 give 0.85-0.87 in the 24-draw run?  Two ensembles, many draws:
#   'gue'   : fixed block-GUE Hamiltonian, U = exp(-2iH) at every step (as in r12);
#   'fresh' : an independent Haar unitary inside each parity block at every step (the setting where the even-spreading
#             assumption is exact on average).
# Reported: mean, standard error, median and the 10-90% range of  S = (D^2/4) sum_l c_l^2  (phase-averaged).
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))
from fastsyk import gue_ham, syk_ham, bdiag, unitary
def block_haar(D, par, r):
    U = np.zeros((D, D), complex)
    for s in (0, 1):
        b = np.where(par == s)[0]; d = len(b); Z = r.normal(size=(d, d))+1j*r.normal(size=(d, d)); Q, R = np.linalg.qr(Z)
        U[np.ix_(b, b)] = Q*(np.diag(R)/abs(np.diag(R)))
    return U
def S_of(N, kind, seed, L=28):
    D = 2**(N//2); Q = N//2; Bd = bdiag(N); par = np.array([bin(i).count('1') & 1 for i in range(D)]); r = np.random.default_rng(seed)
    U = unitary(gue_ham(N, seed), 2.0) if kind == 'gue' else (unitary(syk_ham(N, 4, seed), 2.0) if kind == 'syk4' else None); tot = 0.0
    for a in range(Q):
        X = np.diag(Bd[a]).astype(complex)/D
        for l in range(1, L+1):
            Ul = U if U is not None else block_haar(D, par, r); X = Ul@X@Ul.conj().T; b = Bd[(a+l) % Q]; tot += np.real(np.sum(np.diag(X)*b))**2
            m = b > 0; X = X*(m[:, None] == m[None, :])
    return tot/Q*D*D/4
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); quick = len(sys.argv) > 2 and sys.argv[2] == 'quick'
    plan = [(12, 'fresh', 60), (12, 'gue', 60)] if quick else [(12, 'fresh', 300), (12, 'gue', 300), (12, 'syk4', 300), (14, 'fresh', 200), (14, 'gue', 300), (14, 'syk4', 200), (16, 'gue', 100), (16, 'fresh', 40)]
    for N, kind, nd in plan:
        v = np.array([S_of(N, kind, 1000+s) for s in range(nd)])
        rec = dict(N=N, kind=kind, draws=nd, mean=float(v.mean()), se=float(v.std()/np.sqrt(nd)), median=float(np.median(v)), p10=float(np.quantile(v, 0.1)), p90=float(np.quantile(v, 0.9)))
        out.write(json.dumps(rec)+'\n'); out.flush(); print(rec, flush=True)
