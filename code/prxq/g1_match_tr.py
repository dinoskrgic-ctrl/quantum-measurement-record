# G1e: matchgate circuits with fresh random gates every layer (no Anderson localisation), depth m layers-pairs per measurement.
import os
import sys, numpy as np
sys.path.insert(0, '.'); from g1_circuits import paulis
from g1_circuits import gate
def period(fam, chi, n, r):
    D = 2**n; U = np.eye(D, dtype=complex)
    for off in range(2):
        for i in range(off, n-1, 2): U = gate(fam, chi, [i, i+1], r, n)@U
    return U
n = int(sys.argv[1]); m = int(sys.argv[2]); K = 30; T = int(sys.argv[3]) if len(sys.argv) > 3 else 600; nseq = 300
for seed in [1, 2]:
    chi, Zs = paulis(n); r = np.random.default_rng(seed); D = 2**n; zd = [np.real(np.diag(z)) for z in Zs]
    base = [period('match', chi, n, r) for _ in range(K)]
    pool = []
    for _ in range(K):
        U = np.eye(D, dtype=complex)
        for _ in range(m): U = base[r.integers(K)]@U
        pool.append(U)
    psi = r.normal(size=(nseq, D))+1j*r.normal(size=(nseq, D)); psi /= np.linalg.norm(psi, axis=1, keepdims=True); V = []
    gam = np.prod(zd, axis=0); W = []
    for t in range(T):
        psi = psi@pool[r.integers(K)].T; mm = zd[t % n] > 0; p = np.sum(abs(psi[:, mm])**2, 1).clip(1e-12, 1-1e-12)
        if t >= T//2: V.append(np.mean((2*p-1)**2)); W.append(np.mean(np.sum(abs(psi)**2*gam, 1)**2))
        out = r.random(nseq) < p; psi = np.where(out[:, None], psi*mm, psi*(~mm)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    V = np.mean(V); W = np.mean(W)
    L = 8*n; sc2 = []
    for a in range(n):
        for st in range(4):
            X = np.diag(zd[a]).astype(complex)/D; tot = 0.0
            for l in range(1, L+1):
                U = pool[r.integers(K)]; X = U@X@U.conj().T; c = (a+l) % n; tot += np.real(np.sum(np.diag(X)*zd[c]))**2
                q = zd[c] > 0; X = X*(q[:, None] == q[None, :])
            sc2.append(tot)
    sh = np.mean(sc2)/V; N = 2*n
    print(f"match-TR n={n} m={m} seed={seed}: V(N-1)={V*(N-1):.3f}  <Gamma>^2={W:.3f}  sum c^2/V={sh*100:.1f}% (pred {(N-1)/(2*(N-2))*100:.1f}%)", flush=True)
