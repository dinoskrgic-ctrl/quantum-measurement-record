# Independent check of the ring claim: own closing gate (own random stream), dense matrices, e1_floquet-style run.
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1] + '/code/prxq')
from g1_circuits import floquet
n, L, s0, s1 = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); D = 2**n
def haar4(r):
    z = (r.normal(size=(4, 4)) + 1j*r.normal(size=(4, 4)))/np.sqrt(2); q, rr = np.linalg.qr(z); return q*(np.diag(rr)/abs(np.diag(rr)))
def apply2(U, G, a, b):   # G acts on qubits (a, b), qubit 0 = most significant bit
    T = U.reshape([2]*n + [D]); T = np.moveaxis(T, [a, b], [0, 1]); sh = T.shape
    T = (G @ T.reshape(4, -1)).reshape(sh); T = np.moveaxis(T, [0, 1], [a, b]); return T.reshape(D, D)
def run(U, seed, nseq=500):
    T = max(300, 30*n); r = np.random.default_rng(1000+seed)
    psi = r.normal(size=(nseq, D)) + 1j*r.normal(size=(nseq, D)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    zd = [np.array([((k >> (n-1-i)) & 1) == 0 for k in range(D)]) for i in range(n)]; UT = U.T.copy(); X2 = []
    for t in range(T):
        psi = psi@UT; m = zd[t % n]; p = np.sum(abs(psi[:, m])**2, 1).clip(1e-13, 1-1e-13)
        if t >= T//3: X2.append(np.mean((2*p-1)**2))
        out = r.random(nseq) < p; psi = np.where(out[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    return np.mean(X2)*(D+1)
for s in range(s0, s1+1):
    UF, _ = floquet('haar', n, s); UR = apply2(UF, haar4(np.random.default_rng(50000+s)), n-1, 0)
    print(json.dumps(dict(n=n, L=L, seed=s, V_open=run(np.linalg.matrix_power(UF, L), s), V_ring=run(np.linalg.matrix_power(UR, L), s))), flush=True)
