# G1b: same families, but fresh random gates every period (time-random circuit, as on hardware random-circuit runs).
import os
# A pool of K period-unitaries per realisation, drawn in a random sequence. Stationary statistics over the sequence.
import sys, numpy as np
sys.path.insert(0, '.'); from g1_circuits import paulis, gate, lin_share
def period(fam, chi, n, r):
    D = 2**n; U = np.eye(D, dtype=complex); w = 3 if fam == 'q26' else 2
    for off in range(w):
        for i in range(off, n-w+1, w): U = gate(fam, chi, list(range(i, i+w)), r, n)@U
    return U
def run(fam, n, seed, K=40, nseq=400, T=None):
    chi, Zs = paulis(n); r = np.random.default_rng(seed); pool = [period(fam, chi, n, r) for _ in range(K)]
    T = T or max(240, 24*n); seq = r.integers(0, K, size=T); D = 2**n; zd = [np.real(np.diag(z)) for z in Zs]
    psi = r.normal(size=(nseq, D))+1j*r.normal(size=(nseq, D)); psi /= np.linalg.norm(psi, axis=1, keepdims=True); V = []; I = []
    for t in range(T):
        psi = psi@pool[seq[t]].T; m = zd[t % n] > 0; p = np.sum(abs(psi[:, m])**2, 1).clip(1e-12, 1-1e-12)
        if t >= T//2: V.append(np.mean((2*p-1)**2)); I.append(np.mean(1+p*np.log2(p)+(1-p)*np.log2(1-p)))
        out = r.random(nseq) < p; psi = np.where(out[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    V = np.mean(V); I = np.mean(I)
    L = 8*n if fam == 'match' else 3*n; Gm = np.zeros((n, L+1)); Gm[:, 0] = 1; starts = 6
    for a in range(n):
        acc = np.zeros(L)
        for st in range(starts):
            sq = r.integers(0, K, size=L); X = np.diag(zd[a]).astype(complex)/D
            for l in range(1, L+1):
                U = pool[sq[l-1]]; X = U@X@U.conj().T; c = (a+l) % n; acc[l-1] += np.real(np.sum(np.diag(X)*zd[c]))
                mm = zd[c] > 0; X = X*(mm[:, None] == mm[None, :])
        Gm[a, 1:] = acc/starts
    return V, I, lin_share(Gm, L, V)
fams = sys.argv[1].split(','); ns = [int(x) for x in sys.argv[2].split(',')]
for fam in fams:
    for n in ns:
        for seed in [1, 2]:
            V, I, sh = run(fam, n, seed); D = 2**n; pred = {'match': 1/(2*n-1), 'haar': 1/(D+1)}.get(fam, 2/(D+2))
            print(f"TR {fam:6s} n={n:2d} seed={seed} V/pred={V/pred:.3f}  I*2ln2/V={I*2*np.log(2)/V:.3f}  twopoint share={sh*100:.1f}%  [share pred {'%.1f' % (100*(2*n-1)/(2*(2*n-2))) if fam=='match' else '%.2f' % (100*(1/(D*D/4*pred)))}%]", flush=True)
