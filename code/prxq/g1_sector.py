# G1d: does the parity-sector weight purify? Track w = <Gamma> (total parity) of the conditional state and V vs time.
import os
import sys, numpy as np
sys.path.insert(0, '.'); from g1_circuits import floquet
fam = sys.argv[1]; n = int(sys.argv[2]); m = int(sys.argv[3]); T = int(sys.argv[4]); nseq = 200
for seed in [1, 2]:
    UF, Zs = floquet(fam, n, seed); U = np.linalg.matrix_power(UF, m); D = 2**n; zd = [np.real(np.diag(z)) > 0 for z in Zs]
    gam = np.prod([np.real(np.diag(z)) for z in Zs], axis=0); r = np.random.default_rng(seed)
    psi = r.normal(size=(nseq, D))+1j*r.normal(size=(nseq, D)); psi /= np.linalg.norm(psi, axis=1, keepdims=True); UT = U.T.copy()
    blocks = []; V = []; W = []
    for t in range(T):
        psi = psi@UT; mm = zd[t % n]; p = np.sum(abs(psi[:, mm])**2, 1).clip(1e-12, 1-1e-12)
        V.append(np.mean((2*p-1)**2)); W.append(np.mean(np.sum(abs(psi)**2*gam, 1)**2))
        out = r.random(nseq) < p; psi = np.where(out[:, None], psi*mm, psi*(~mm)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    V = np.array(V); W = np.array(W); pred = 2/(D+2)
    for a, b in [(100, 200), (400, 600), (T//2, 3*T//4), (3*T//4, T)]:
        if b <= T: print(f"{fam} n={n} m={m} seed={seed} t={a}-{b}: V/sectorHaar={V[a:b].mean()/pred:.3f}  <Gamma>^2={W[a:b].mean():.3f}", flush=True)
