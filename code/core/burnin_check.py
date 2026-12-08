# Burn-in / purification check: record-only optimal filter (density matrix from I/D) vs the pure-start filter used so far.
import sys, numpy as np
sys.path.insert(0, '.'); from fastsyk import *
def H2(p): p = np.clip(p, 1e-12, 1-1e-12); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
def mixed_curve(U, Bd, nseq, T, seed=3):
    Q = len(Bd); D = len(U); r = np.random.default_rng(seed); rho = np.repeat((np.eye(D, dtype=complex)/D)[None], nseq, 0); Ud = U.conj().T; hs = []
    for t in range(T):
        rho = U@rho@Ud; m = Bd[t % Q] > 0; p = np.real(np.einsum('bii->bi', rho)[:, m].sum(1)).clip(0, 1); hs.append(H2(p).mean())
        o = r.random(nseq) < p; keep = np.where(o[:, None], m[None, :], ~m[None, :])
        rho = rho*keep[:, :, None]*keep[:, None, :]; rho /= np.real(np.einsum('bii->b', rho))[:, None, None]
    return np.array(hs)
def pure_curve(U, Bd, nseq, T, seed=3):
    Q = len(Bd); D = len(U); r = np.random.default_rng(seed); UT = U.T.copy(); psi = r.normal(size=(nseq, D)) + 1j*r.normal(size=(nseq, D)); psi /= np.linalg.norm(psi, axis=1, keepdims=True); hs = []
    for t in range(T):
        psi = psi@UT; m = Bd[t % Q] > 0; p = np.sum(np.abs(psi[:, m])**2, 1).clip(0, 1); hs.append(H2(p).mean())
        o = r.random(nseq) < p; psi = np.where(o[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    return np.array(hs)
N, model, T, nseq = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
H = gue_ham(N, 1) if model == 'GUE' else syk_ham(N, int(model[3:]), 1); U = unitary(H, 0.5); Bd = bdiag(N)
hm = mixed_curve(U, Bd, nseq, T); hp = pure_curve(U, Bd, nseq, T)
for lo, hi in [(32, 96), (96, 200), (T-100, T)]:
    print(f"N={N} {model} t in [{lo},{hi}): I_mixed(record-only) {1-hm[lo:hi].mean():.5f}   I_pure-start {1-hp[lo:hi].mean():.5f}", flush=True)
