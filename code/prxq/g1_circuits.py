# G1: qubit brickwork circuits with cyclic mid-circuit Z measurements (one site per period).
import os
# Gate families: 'match' (free: q=2 Majorana generators on 2 sites), 'ferm4' (parity-preserving, q=2+q=4 on 2 sites),
# 'q26' (q=2+q=6 on 3 sites: chaotic but q = 2 mod 4), 'haar' (Haar U(4) on 2 sites, no symmetry).
# Outputs: selection-rule check (exact window probabilities), V = E[(2p-1)^2], I = E[1-H2(p)], linear (two-point) share.
import sys, itertools, numpy as np
def paulis(n):
    X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex); I2 = np.eye(2)
    def op(lst):
        out = np.array([[1]], complex)
        for o in lst: out = np.kron(out, o)
        return out
    chi = []
    for i in range(n):
        chi.append(op([Z]*i+[X]+[I2]*(n-i-1))); chi.append(op([Z]*i+[Y]+[I2]*(n-i-1)))
    Zs = [op([I2]*i+[Z]+[I2]*(n-i-1)) for i in range(n)]
    return chi, Zs
def herm_exp(G):
    w, V = np.linalg.eigh(G); return (V*np.exp(-1j*w))@V.conj().T
def mono(chi, idx):
    M = np.eye(chi[0].shape[0], dtype=complex)
    for k in idx: M = M@chi[k]
    q = len(idx); ph = 1j**(q*(q-1)//2)      # makes the monomial Hermitian
    return ph*M
def gate(fam, chi, sites, r, n):
    D = chi[0].shape[0]
    if fam == 'haar':
        i = sites[0]; A = r.normal(size=(4, 4))+1j*r.normal(size=(4, 4)); q, R = np.linalg.qr(A); q = q*(np.diag(R)/abs(np.diag(R)))
        return np.kron(np.kron(np.eye(2**i), q), np.eye(2**(n-i-2)))
    maj = [m for s in sites for m in (2*s, 2*s+1)]; G = np.zeros((D, D), complex)
    orders = {'match': [2], 'ferm4': [2, 4], 'q26': [2, 6]}[fam]
    for q in orders:
        for idx in itertools.combinations(maj, q): G += r.normal()*mono(chi, idx)
    return herm_exp(G*0.7)
def floquet(fam, n, seed):
    chi, Zs = paulis(n); r = np.random.default_rng(seed); D = 2**n; U = np.eye(D, dtype=complex)
    w = 3 if fam == 'q26' else 2
    for off in range(w):
        for i in range(off, n-w+1, w): U = gate(fam, chi, list(range(i, i+w)), r, n)@U
    return U, Zs
def selection_check(U, Zs, k):
    n = len(Zs); D = U.shape[0]; P = [[(np.eye(D)+s*Zs[a])/2 for s in (1, -1)] for a in range(n)]
    leaves = {(): np.eye(D)/D}
    for t in range(k):
        new = {}
        for key, rho in leaves.items():
            rr = U@rho@U.conj().T
            for si, s in enumerate((1, -1)): Pm = P[t % n][si]; new[key+(s,)] = Pm@rr@Pm
        leaves = new
    pr = {key: np.real(np.trace(r_)) for key, r_ in leaves.items()}
    return max(abs(pr[s]-pr[tuple(-x for x in s)])/(pr[s]+pr[tuple(-x for x in s)]) for s in pr)
def stats(U, Zs, nseq=400, T=None, seed=1):
    n = len(Zs); D = U.shape[0]; T = T or max(200, 20*n); r = np.random.default_rng(seed)
    psi = r.normal(size=(nseq, D))+1j*r.normal(size=(nseq, D)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    zd = [np.real(np.diag(z)) > 0 for z in Zs]; V = []; I = []; UT = U.T.copy()
    for t in range(T):
        psi = psi@UT; m = zd[t % n]; p = np.sum(abs(psi[:, m])**2, 1).clip(1e-12, 1-1e-12)
        if t >= T//2:
            V.append(np.mean((2*p-1)**2)); I.append(np.mean(1+p*np.log2(p)+(1-p)*np.log2(1-p)))
        out = r.random(nseq) < p; psi = np.where(out[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    return np.mean(V), np.mean(I)
def record_corr(U, Zs, L):
    n = len(Zs); D = U.shape[0]; zd = [np.real(np.diag(z)) for z in Zs]; Gm = np.zeros((n, L+1)); Gm[:, 0] = 1; Ud = U.conj().T
    for a in range(n):
        X = np.diag(zd[a]).astype(complex)/D
        for l in range(1, L+1):
            X = U@X@Ud; c = (a+l) % n; Gm[a, l] = np.real(np.sum(np.diag(X)*zd[c]))
            m = zd[c] > 0; X = X*(m[:, None] == m[None, :])
    return Gm
def lin_share(Gm, L, V):
    n = Gm.shape[0]; out = []
    for a in range(n):
        times = list(range(-L, 0))
        def C(t1, t2):
            if t1 > t2: t1, t2 = t2, t1
            return Gm[(a+t1) % n, t2-t1]
        S = np.array([[C(t1, t2) for t2 in times] for t1 in times]); c = np.array([C(t1, 0) for t1 in times])
        out.append(c@np.linalg.solve(S, c))
    return np.mean(out)/V
if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'sel':
        for fam in ['match', 'ferm4', 'q26', 'haar']:
            for n in [4, 5]:
                U, Zs = floquet(fam, n, 1); print(f"selection {fam:6s} n={n}: max|P(s)-P(-s)|/(P(s)+P(-s)) over 2^8 windows = {selection_check(U, Zs, 8):.1e}", flush=True)
    else:
        fams = sys.argv[2].split(','); ns = [int(x) for x in sys.argv[3].split(',')]
        for fam in fams:
            for n in ns:
                for seed in [1, 2, 3]:
                    U, Zs = floquet(fam, n, seed); D = 2**n; V, I = stats(U, Zs, seed=seed)
                    L = 3*n if fam != 'match' else 8*n; sh = lin_share(record_corr(U, Zs, L), L, V)
                    pred = {'match': 1/(2*n-1), 'haar': 1/(D+1)}.get(fam, 2/(D+2))
                    print(f"{fam:6s} n={n:2d} seed={seed} V={V:.5f} V/pred={V/pred:.3f}  I={I:.5f} I*2ln2/V={I*2*np.log(2)/V:.3f}  twopoint share={sh*100:.1f}%", flush=True)
