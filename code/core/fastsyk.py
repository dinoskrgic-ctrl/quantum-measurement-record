# Fast monitored-SYK toolkit (numpy only). Majoranas as Pauli strings c * X^x Z^z on Q = N/2 qubits (bit j = qubit j).
# chi_{2j} = Z^{<j} X_j, chi_{2j+1} = Z^{<j} Y_j = i X_j Z^{<=j}. Measured operators B_a = i chi_{2a} chi_{2a+1} (diagonal).
import numpy as np, itertools, os
# Normalisation: SYKNORM=ext (default): Tr H^2/D = N/4 (extensive, standard-SYK-like); SYKNORM=fixed: Tr H^2/D = 1.
def _scale(N): return np.sqrt(N/4) if os.environ.get('SYKNORM', 'ext') == 'ext' else 1.0
def maj(N):
    out = []
    for j in range(N//2):
        m = (1 << j) - 1
        out += [(1+0j, 1 << j, m), (1j, 1 << j, m | (1 << j))]
    return out
def pmul(p1, p2):
    c1, x1, z1 = p1; c2, x2, z2 = p2
    return (c1*c2*(-1)**bin(z1 & x2).count('1'), x1 ^ x2, z1 ^ z2)
def dense(terms, D):
    # terms: list of (coef, (c, x, z)) -> dense matrix sum coef * c X^x Z^z ;  (X^x Z^z)|r> = (-1)^{z.r} |r ^ x>
    H = np.zeros((D, D), complex); r = np.arange(D)
    par = lambda v: np.array([bin(int(t)).count('1') & 1 for t in v])
    cache = {}
    for coef, (c, x, z) in terms:
        if z not in cache: cache[z] = 1-2*par(r & z)
        H[r ^ x, r] += coef*c*cache[z]
    return H
def syk_ham(N, q, seed, nodiag=False):
    """q-body SYK, Hermitian monomials i^{q(q-1)/2} chi...chi, Gaussian couplings, normalised per SYKNORM."""
    ch = maj(N); r = np.random.default_rng(seed); terms = []
    for idx in itertools.combinations(range(N), q):
        p = (1+0j, 0, 0)
        for i in idx: p = pmul(p, ch[i])
        g = r.normal()
        if nodiag and all((i ^ 1) in idx for i in idx): continue   # drop terms that are products of measured pair parities
        terms.append((g*(1j**(q*(q-1)//2)), p))
    H = dense(terms, 2**(N//2)); H = (H + H.conj().T)/2
    return _scale(N)*H/np.sqrt(np.trace(H@H).real/len(H))
def gue_ham(N, seed):
    D = 2**(N//2); r = np.random.default_rng(seed); par = np.array([bin(i).count('1') & 1 for i in range(D)])
    H = np.zeros((D, D), complex)
    for s in (0, 1):
        b = np.where(par == s)[0]; A = r.normal(size=(len(b),)*2) + 1j*r.normal(size=(len(b),)*2); H[np.ix_(b, b)] = (A+A.conj().T)/2
    return _scale(N)*H/np.sqrt(np.trace(H@H).real/D)
def bdiag(N):
    """diagonals of B_a = i chi_{2a} chi_{2a+1} (entries ±1)."""
    ch = maj(N); D = 2**(N//2); out = []
    for a in range(N//2):
        c, x, z = pmul(ch[2*a], ch[2*a+1]); assert x == 0
        out.append(np.real(1j*c*(1-2*np.array([bin(r & z).count('1') & 1 for r in range(D)]))))
    return out
def unitary(H, dt):
    w, V = np.linalg.eigh(H); return (V*np.exp(-1j*w*dt))@V.conj().T
def record_corr(U, Bd, L):
    """G[a, l] = E[s_t s_{t+l}] for record at phase a, lags 1..L (exact; infinite-T stationary ensemble)."""
    Q = len(Bd); D = len(U); Ud = U.conj().T; G = np.zeros((Q, L+1)); G[:, 0] = 1
    for a in range(Q):
        X = np.diag(Bd[a]).astype(complex)/D
        for l in range(1, L+1):
            X = U@X@Ud; b = Bd[(a+l) % Q]; G[a, l] = np.real(np.sum(np.diag(X)*b))
            m = (b > 0); X = X*(m[:, None] == m[None, :])     # dephase: keep blocks diagonal in the measured parity
    return G
def linear_info(G, L, Q, weights=None):
    """bits of the best linear predictor of s_t from the previous L outcomes, ~ R^2/(2 ln 2), phase-averaged."""
    out = []
    for a in range(Q):
        times = [-k for k in range(L, 0, -1)]   # past times relative to t
        def C(t1, t2):
            if t1 > t2: t1, t2 = t2, t1
            return G[(a+t1) % Q, t2-t1]
        S = np.array([[C(t1, t2) for t2 in times] for t1 in times]); c = np.array([C(t1, 0) for t1 in times])
        R2 = c@np.linalg.solve(S, c); out.append(-0.5*np.log2(1-R2))   # Gaussian-channel info; ~R2/(2ln2) when small
    w = np.ones(Q)/Q if weights is None else weights
    return float(np.dot(w, out))
def entropy_rate(U, Bd, nseq=4000, T=96, START=32, seed=1):
    Q = len(Bd); D = len(U); r = np.random.default_rng(seed); UT = U.T.copy()
    psi = r.normal(size=(nseq, D)) + 1j*r.normal(size=(nseq, D)); psi /= np.linalg.norm(psi, axis=1, keepdims=True); hs = []
    for t in range(T):
        psi = psi@UT; m = Bd[t % Q] > 0; pp = np.sum(np.abs(psi[:, m])**2, 1).clip(0, 1)
        if t >= START: hs.append(-(pp*np.log2(np.clip(pp, 1e-12, 1))+(1-pp)*np.log2(np.clip(1-pp, 1e-12, 1))))
        out = r.random(nseq) < pp; psi = np.where(out[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    hs = np.array(hs).mean(0); return hs.mean(), hs.std()/np.sqrt(nseq)
