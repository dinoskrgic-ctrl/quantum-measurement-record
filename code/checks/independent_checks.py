# Independent checks of the central formulas. This file shares no code with the rest of the package: operators are built
# from Kronecker products, probabilities by brute force. Each check prints PASS or FAIL.   Run: python code/checks/independent_checks.py
import itertools, numpy as np
from scipy.linalg import expm
from scipy.integrate import quad
from scipy.special import digamma, betaln
rng = np.random.default_rng(12345); ok_all = True
def report(name, ok, detail):
    global ok_all; ok_all &= bool(ok); print(('PASS' if ok else 'FAIL'), '|', name, '|', detail, flush=True)
X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex); I2 = np.eye(2, dtype=complex)
def kron(ops):
    out = np.array([[1]], complex)
    for o in ops: out = np.kron(out, o)
    return out
def majoranas(n): return [kron([Z]*j+[P]+[I2]*(n-j-1)) for j in range(n) for P in (X, Y)]
def syk(chi, q, seed):
    r = np.random.default_rng(seed); D = len(chi[0]); H = np.zeros((D, D), complex)
    for idx in itertools.combinations(range(len(chi)), q):
        M = np.eye(D, dtype=complex)
        for k in idx: M = M@chi[k]
        H += r.normal()*(1j**(q*(q-1)//2))*M
    H = (H+H.conj().T)/2; return H/np.sqrt(np.trace(H@H).real/D)
def record_table(U, Bs, rho0, T):
    leaves = {(): rho0}; D = len(U)
    for t in range(T):
        new = {}; B = Bs[t % len(Bs)]
        for k, rho in leaves.items():
            rr = U@rho@U.conj().T
            for s in (1, -1): P = (np.eye(D)+s*B)/2; new[k+(s,)] = P@rr@P
        leaves = new
    return {k: np.trace(v).real for k, v in leaves.items()}

# 1. outcome-reversal symmetry: q = 2 and 6 symmetric, q = 4 not; odd correlators vanish
n = 4; chi = majoranas(n); D = 2**n; Bs = [1j*chi[2*a]@chi[2*a+1] for a in range(n)]
for q, want in [(2, True), (6, True), (4, False)]:
    P = record_table(expm(-1j*syk(chi, q, 3)*0.9), Bs, np.eye(D)/D, 7); a = max(abs(P[s]-P[tuple(-x for x in s)]) for s in P)
    c3 = max(abs(sum(p*s[i]*s[j]*s[k] for s, p in P.items())) for i, j, k in itertools.combinations(range(7), 3))
    report('symmetry P(s) = P(-s), SYK%d, N = 8' % q, (a < 1e-12 and c3 < 1e-12) if want else (a > 1e-3), 'max|P(s)-P(-s)| = %.1e, max 3-point = %.1e' % (a, c3))

# 2. Gaussian covariance filter against brute force (evolution and measurement update as stated in App. E of the draft)
H2 = syk(chi, 2, 5); U = expm(-1j*H2*0.7); N = 2*n
R = np.array([[np.trace(chi[j]@U.conj().T@chi[i]@U).real/D for j in range(N)] for i in range(N)])          # U^dag chi_i U = sum_j R_ij chi_j
cov = lambda psi: np.array([[0 if i == j else (1j*psi.conj()@chi[i]@chi[j]@psi).real for j in range(N)] for i in range(N)])
psi = np.zeros(D, complex); psi[0] = 1; M = cov(psi); err_ev, err_me, err_p = 0, 0, 0
for t in range(10):
    psi = U@psi; M = R@M@R.T; err_ev = max(err_ev, abs(M-cov(psi)).max())
    a, b = 2*(t % n), 2*(t % n)+1; p_bf = ((np.eye(D)+Bs[t % n])/2@psi); p_plus = np.vdot(p_bf, p_bf).real; err_p = max(err_p, abs(p_plus-(1+M[a, b])/2))
    s = 1 if rng.random() < p_plus else -1; psi = (np.eye(D)+s*Bs[t % n])/2@psi; psi /= np.linalg.norm(psi)
    Mn = M + s*(np.outer(M[b], M[a])-np.outer(M[a], M[b]))/(1+s*M[a, b]); Mn[[a, b], :] = 0; Mn[:, [a, b]] = 0; Mn[a, b] = s; Mn[b, a] = -s; M = Mn
    err_me = max(err_me, abs(M-cov(psi)).max())
report('Gaussian filter vs state vector, N = 8', max(err_ev, err_me, err_p) < 1e-9, 'evolution %.1e, update %.1e, outcome probability %.1e' % (err_ev, err_me, err_p))

# 3. Beta law: closed form against quadrature
worst = 0
for m in [2, 6, 32, 512]:
    al = m/2; f = lambda p: (1+(p*np.log2(p)+(1-p)*np.log2(1-p)))*np.exp((al-1)*(np.log(p)+np.log(1-p))-betaln(al, al))
    worst = max(worst, abs(quad(f, 0, 1, limit=400)[0]-(1-(digamma(m+1)-digamma(m/2+1))/np.log(2))))
report('I(m) = 1 - (H_m - H_{m/2})/ln 2 vs quadrature, m = 2, 6, 32, 512', worst < 1e-7, 'largest difference %.1e bits' % worst)

# 4. one-step formula (chaotic): Monte Carlo over Haar states, projected by B', evolved, asked about B
nq = 5; d = 2**nq; Bp = kron([Z]+[I2]*(nq-1)); B = kron([I2, Z]+[I2]*(nq-2))
A = rng.normal(size=(d, d))+1j*rng.normal(size=(d, d)); Hh = (A+A.conj().T)/2; Hh /= np.sqrt(np.trace(Hh@Hh).real/d)
for tt in [0.3, 0.8, 3.0]:
    Uh = expm(-1j*Hh*tt); O = Uh.conj().T@B@Uh; F = np.trace(Bp@O@Bp@O).real/d; c1 = np.trace(Bp@O).real/d
    pred = (1+F+d*c1**2)/(d+2); S = 200000
    phi = rng.normal(size=(S, d))+1j*rng.normal(size=(S, d)); phi /= np.linalg.norm(phi, axis=1, keepdims=True); bp = np.diag(Bp).real
    pp = np.sum(abs(phi)**2*(bp > 0), 1); s = np.where(rng.random(S) < pp, 1, -1); phi = phi*((bp[None, :]*s[:, None]) > 0); phi /= np.linalg.norm(phi, axis=1, keepdims=True)
    x = np.einsum('si,ij,sj->s', phi.conj(), O, phi).real; mc = np.mean(x**2); se = np.std(x**2)/np.sqrt(S)
    report('one-step formula, chaotic, d = 32, t = %.1f (F = %.2f)' % (tt, F), abs(mc-pred) < 4*se, 'Monte Carlo %.5f +- %.5f, formula %.5f' % (mc, se, pred))

# 5. one-step formula (free fermions): Monte Carlo over Gaussian-Haar covariances
N = 12; M0 = np.zeros((N, N))
for a in range(N//2): M0[2*a, 2*a+1] = 1; M0[2*a+1, 2*a] = -1
Ag = rng.normal(size=(N, N)); Rr = expm(0.35*(Ag-Ag.T)); Pb = Rr[np.ix_([2, 3], [0, 1])]; w = np.linalg.det(Pb); pred = w**2+(1-np.sum(Pb**2)+w**2)/(N-3)
S = 200000; Q, Rq = np.linalg.qr(rng.normal(size=(S, N, N))); Q = Q*np.sign(np.diagonal(Rq, axis1=1, axis2=2))[:, None, :]; Q[np.linalg.det(Q) < 0, :, 0] *= -1
M = Q@M0@np.transpose(Q, (0, 2, 1)); a, b = 0, 1; mab = M[:, a, b]; s = np.where(rng.random(S) < (1+mab)/2, 1.0, -1.0); Ma, Mb = M[:, a, :].copy(), M[:, b, :].copy()
M = M + s[:, None, None]*(Mb[:, :, None]*Ma[:, None, :]-Ma[:, :, None]*Mb[:, None, :])/(1+s*mab)[:, None, None]; M[:, [a, b], :] = 0; M[:, :, [a, b]] = 0; M[:, a, b] = s; M[:, b, a] = -s
xs = (Rr@M@Rr.T)[:, 2, 3]; mc = np.mean(xs**2); se = np.std(xs**2)/np.sqrt(S)
report('one-step formula, free fermions, N = 12', abs(mc-pred) < 4*se, 'Monte Carlo %.5f +- %.5f, formula %.5f (law 1/(N-1) = %.5f)' % (mc, se, pred, 1/(N-1)))

# 6. second-moment theorem from the first step of a product state (Haar step on 4 qubits, no symmetry)
d = 16; S = 100000; G = rng.normal(size=(S, d))+1j*rng.normal(size=(S, d)); G /= np.linalg.norm(G, axis=1, keepdims=True)      # U|0> for Haar U is a Haar state
x = np.sum(abs(G)**2*np.diag(kron([Z]+[I2]*3)).real, 1); mc = np.mean(x**2); se = np.std(x**2)/np.sqrt(S)
p = (1+x)/2; Imc = np.mean(1+p*np.log2(p)+(1-p)*np.log2(1-p)); Ise = np.std(1+p*np.log2(p)+(1-p)*np.log2(1-p))/np.sqrt(S); Iex = 1-(digamma(d+1)-digamma(d/2+1))/np.log(2)
report('V = 1/(D+1) and I = I(D) for a Haar step, D = 16', abs(mc-1/(d+1)) < 4*se and abs(Imc-Iex) < 4*Ise, 'V(D+1) = %.4f, I = %.5f vs %.5f' % (mc*(d+1), Imc, Iex))
print('ALL PASS' if ok_all else 'SOME CHECKS FAILED')
