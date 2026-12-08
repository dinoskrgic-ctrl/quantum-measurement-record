# E1/E2: fixed (Floquet) dynamics, record statistics vs the Beta law.
# usage: python -I e1_floquet.py PKGROOT family n L draws [mode]   (env: S0 first seed, default 1; TOFF trajectory-seed offset, default 1000; TT measurements; PKGROOT = repo root)
#  family: haar (fixed Haar brickwork, L periods per measurement), ki_sd (self-dual kicked Ising, random h), ki_gen (generic KI)
#  mode: cyc (measure Z_{t mod n}) or one (always Z_0)
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1] + '/code/prxq')
from g1_circuits import floquet, paulis
fam, n, L, draws = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); mode = sys.argv[6] if len(sys.argv) > 6 else 'cyc'
D = 2**n
def ki(n, seed, J, b):
    r = np.random.default_rng(seed); h = r.uniform(0.2, 1.0, n)*np.pi/4   # random longitudinal fields, open chain
    z = np.array([[1 - 2*((k >> (n-1-i)) & 1) for i in range(n)] for k in range(D)], float)
    diag = J*np.sum(z[:, :-1]*z[:, 1:], 1) + z@h
    Uz = np.exp(-1j*diag)
    ux = np.array([[np.cos(b), -1j*np.sin(b)], [-1j*np.sin(b), np.cos(b)]]); Ux = np.array([[1]], complex)
    for i in range(n): Ux = np.kron(Ux, ux)
    return Ux*Uz[None, :]
def run(U, seed, nseq=int(__import__("os").environ.get("NSEQ", 500)), T=None):
    T = T or int(__import__("os").environ.get("TT", max(300, 30*n))); r = np.random.default_rng(int(__import__("os").environ.get("TOFF", 1000))+seed)
    psi = r.normal(size=(nseq, D)) + 1j*r.normal(size=(nseq, D)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    zd = [np.array([((k >> (n-1-i)) & 1) == 0 for k in range(D)]) for i in range(n)]
    UT = U.T.copy(); X2 = []; X4 = []; Ib = []
    for t in range(T):
        psi = psi@UT; m = zd[t % n] if mode == 'cyc' else zd[0]
        p = np.sum(abs(psi[:, m])**2, 1).clip(1e-13, 1-1e-13); x = 2*p - 1
        if t >= T//3:
            X2.append(np.mean(x**2)); X4.append(np.mean(x**4)); Ib.append(np.mean(1 + p*np.log2(p) + (1-p)*np.log2(1-p)))
        out = r.random(nseq) < p; psi = np.where(out[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    return np.mean(X2), np.mean(X4), np.mean(Ib)
from scipy.special import digamma
def Iexact(mm): return 1 - (digamma(mm+1) - digamma(mm/2+1))/np.log(2)
mm = D   # no symmetry for haar and KI with fields
for s in range(int(__import__("os").environ.get("S0",1)), draws+1):
    if fam == 'haar': UF, _ = floquet('haar', n, s); U = np.linalg.matrix_power(UF, L)
    elif fam == 'ki_sd': U = np.linalg.matrix_power(ki(n, s, np.pi/4, np.pi/4), L)
    elif fam == 'ki_gen': U = np.linalg.matrix_power(ki(n, s, 0.6, 0.9), L)
    V, X4, I = run(U, s)
    print(json.dumps(dict(fam=fam, n=n, L=L, mode=mode, seed=s, V_ratio=V*(mm+1), I_ratio=I/Iexact(mm), m4=X4/V**2, m4_beta=3*(mm+1)/(mm+3))), flush=True)
