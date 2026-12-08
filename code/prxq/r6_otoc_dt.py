# Finite-dt excess of the chaotic typicality law from the OTOC of consecutive measured operators.
import os
# One-step model: conditional state = Haar state in the even sector, projected by the last measurement (B' = B_{t-1}),
# then evolved by U and asked about B = B_t.  Exact for that model:
#   V1 = (1/2) sum_s [Tr(O_s^2) + (Tr O_s)^2] / (d_s (d_s + 1)),  O_s = P_s O P_s on S_s = even sector ∩ {B' = s}, O = U^† B U
# Large-d form:  V1 / V_typ ≈ 1 + F + C^2 (D/2),  F = Tr_even(B' O B' O)/(D/2)  (infinite-T OTOC),  C = Tr_even(B' O)/(D/2).
import sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core')); from fastsyk import syk_ham, gue_ham, bdiag, unitary
def ham(N, model, seed): return gue_ham(N, seed) if model == 'GUE' else syk_ham(N, int(model[3]), seed)
def analyse(N, model, seed, dt):
    H = ham(N, model, seed); U = unitary(H, dt); Bd = bdiag(N); Q = N//2; D = len(U)
    par = np.array([bin(i).count('1') & 1 for i in range(D)]); ev = np.where(par == 0)[0]; d = len(ev)
    Ue = U[np.ix_(ev, ev)]                        # H conserves parity -> block
    res = []
    for a in range(Q):                             # B' = pair a-1, B = pair a (cyclic order of the protocol)
        bp = Bd[(a-1) % Q][ev]; b = Bd[a][ev]
        O = Ue.conj().T @ (b[:, None]*Ue)          # U^† B U on the even sector
        F = np.real(np.sum((bp[:, None]*O*bp[None, :])*O.T))/d   # Tr(B' O B' O)/d
        C = np.real(np.sum(bp*np.diag(O)))/d
        V1 = 0.0
        for s in (+1, -1):
            idx = np.where(bp == s)[0]; Os = O[np.ix_(idx, idx)]; ds = len(idx)
            V1 += 0.5*(np.real(np.sum(Os*Os.T)) + np.real(np.trace(Os))**2)/(ds*(ds+1))
        res.append((F, C, V1))
    F, C, V1 = np.mean(res, 0); Vt = 2/(D+2)
    return dict(N=N, model=model, seed=seed, dt=dt, F=F, C2D2=C**2*d, V1_over_typ=V1/Vt, approx=1+F+C**2*d)
def kstep(N, model, seed, dt, kmax=8, nseq=400, rs=7):
    """V_k / V_typ: Haar start in even sector, k real monitored steps, then the bias variance at step k+1 (averaged over phases)."""
    H = ham(N, model, seed); U = unitary(H, dt); Bd = bdiag(N); Q = N//2; D = len(U); UT = U.T.copy()
    par = np.array([bin(i).count('1') & 1 for i in range(D)]); even = par == 0; r = np.random.default_rng(rs); out = np.zeros(kmax+1)
    for a0 in range(Q):
        psi = (r.normal(size=(nseq, D))+1j*r.normal(size=(nseq, D)))*even; psi /= np.linalg.norm(psi, axis=1, keepdims=True)
        for k in range(kmax+1):
            psi = psi@UT; b = Bd[(a0+k) % Q]; x = np.sum(abs(psi)**2*b, 1); out[k] += np.mean(x**2)/Q
            p = ((1+x)/2).clip(0, 1); o = r.random(nseq) < p; m = b > 0
            psi = np.where(o[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    return (out/(2/(D+2))).tolist()
if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'otoc':
        for N in [12, 14, 16, 18, 20]:
            for model in ['GUE', 'SYK4']:
                for dt in [0.25, 0.5, 1.0, 2.0]:
                    for seed in [1, 2]:
                        print(json.dumps(analyse(N, model, seed, dt)), flush=True)
    if mode == 'kstep':
        N = int(sys.argv[2])
        for model in ['GUE', 'SYK4']:
            for dt in [0.5, 1.0]:
                print(json.dumps(dict(N=N, model=model, dt=dt, Vk=kstep(N, model, 1, dt, nseq=int(sys.argv[3])))), flush=True)
