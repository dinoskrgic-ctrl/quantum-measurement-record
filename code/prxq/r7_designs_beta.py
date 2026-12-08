# Exact typicality for time-random dynamics (2-design theorem) and the exact Beta law for I.
import os
# (a) chaotic: fresh Haar unitary inside each parity sector every step, fixed-parity start  -> V = 2/(D+2) at every step,
#     I = 1 - [psi(d+1) - psi(d/2+1)]/ln 2, d = D/2  (p = (1+x)/2 ~ Beta(d/2, d/2)).
# (b) free: fresh Haar SO(N) single-particle rotation every step, pure Gaussian start -> V = 1/(N-1) exactly.
import sys, numpy as np
from scipy.special import digamma
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core')); from fastsyk import bdiag
def haar(d, r, n):
    Z = (r.normal(size=(n, d, d))+1j*r.normal(size=(n, d, d)))/np.sqrt(2); Q, R = np.linalg.qr(Z)
    dg = np.diagonal(R, axis1=1, axis2=2); return Q*(dg/abs(dg))[:, None, :]
def chaotic(N, T=30, nseq=4000, seed=1):
    r = np.random.default_rng(seed); D = 2**(N//2); Bd = bdiag(N); Q = N//2
    par = np.array([bin(i).count('1') & 1 for i in range(D)]); ev = np.where(par == 0)[0]; d = len(ev)
    psi = np.zeros((nseq, d), complex); psi[:, 0] = 1     # product state |0...0> (even sector)
    Vs, Is = [], []
    for t in range(T):
        U = haar(d, r, nseq); psi = np.einsum('nij,nj->ni', U, psi); b = Bd[t % Q][ev]; x = np.sum(abs(psi)**2*b, 1); p = ((1+x)/2).clip(1e-15, 1-1e-15)
        Vs.append(np.mean(x**2)); Is.append(np.mean(1+p*np.log2(p)+(1-p)*np.log2(1-p)))
        o = r.random(nseq) < p; m = b > 0; psi = np.where(o[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    I_exact = 1-(digamma(d+1)-digamma(d/2+1))/np.log(2)
    return dict(N=N, V_over_pred=np.mean(Vs)/(2/(D+2)), V_first_step=Vs[0]/(2/(D+2)), I=np.mean(Is), I_exact=I_exact, I_smallbias=(2/(D+2))/(2*np.log(2)),
                se_I=np.std(Is)/np.sqrt(T))
def haar_so(N, r, n):
    Q, R = np.linalg.qr(r.normal(size=(n, N, N))); Q = Q*np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
    Q[np.linalg.det(Q) < 0, :, 0] *= -1
    return Q
def free(N, T=60, nseq=2000, seed=1):
    r = np.random.default_rng(seed); Q = N//2; M = np.zeros((nseq, N, N))
    for a in range(Q): M[:, 2*a, 2*a+1] = 1; M[:, 2*a+1, 2*a] = -1     # pure Gaussian product state
    Vs, Is, X4 = [], [], []
    for t in range(T):
        O = haar_so(N, r, len(M)); M = O@M@np.transpose(O, (0, 2, 1))
        a, b = 2*(t % Q), 2*(t % Q)+1; mab = M[:, a, b]; p = ((1+mab)/2).clip(1e-15, 1-1e-15)
        Vs.append(np.mean(mab**2)); X4.append(np.mean(mab**4)); Is.append(np.mean(1+p*np.log2(p)+(1-p)*np.log2(1-p)))
        s = np.where(r.random(nseq) < p, 1.0, -1.0); den = (1+s*mab)[:, None, None]; Ma, Mb = M[:, a, :], M[:, b, :]
        M = M + s[:, None, None]*(-Ma[:, :, None]*Mb[:, None, :] + Mb[:, :, None]*Ma[:, None, :])/den
        M[:, [a, b], :] = 0; M[:, :, [a, b]] = 0; M[:, a, b] = s; M[:, b, a] = -s
    V = np.mean(Vs); return dict(N=N, V_times_Nm1=V*(N-1), x4_over_V2=np.mean(X4)/V**2, I=np.mean(Is), I_smallbias=V/(2*np.log(2)))
def nosym(n, T=30, nseq=4000, seed=1):
    """fresh Haar unitary on the full 2^n-dimensional space every step, start |0...0>, Z measured cyclically: m = D."""
    r = np.random.default_rng(seed); D = 2**n; zd = [1-2*((np.arange(D) >> a) & 1) for a in range(n)]
    psi = np.zeros((nseq, D), complex); psi[:, 0] = 1; Vs, Is = [], []
    for t in range(T):
        U = haar(D, r, nseq); psi = np.einsum('nij,nj->ni', U, psi); b = zd[t % n]; x = np.sum(abs(psi)**2*b, 1); p = ((1+x)/2).clip(1e-15, 1-1e-15)
        Vs.append(np.mean(x**2)); Is.append(np.mean(1+p*np.log2(p)+(1-p)*np.log2(1-p)))
        o = r.random(nseq) < p; m = b > 0; psi = np.where(o[:, None], psi*m, psi*(~m)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    return dict(n=n, V_over_pred=np.mean(Vs)*(D+1), I=np.mean(Is), I_exact=1-(digamma(D+1)-digamma(D/2+1))/np.log(2), se_I=np.std(Is)/np.sqrt(T))
if __name__ == '__main__':
    import json
    out = open(sys.argv[1], 'a') if len(sys.argv) > 1 else None
    def emit(kind, rec):
        rec = {k: float(v) for k, v in rec.items()}; rec['kind'] = kind; print(rec, flush=True)
        if out: out.write(json.dumps(rec)+'\n'); out.flush()
    for N in [4, 6, 8, 10, 12]: emit('sector', chaotic(N))
    for n in [1, 2, 3, 4, 5]: emit('nosym', nosym(n))
    for N in [4, 8, 16, 32, 64]:
        rec = free(N, nseq=1000 if N < 64 else 300); rec['se_I'] = 0.0; emit('free', rec)
