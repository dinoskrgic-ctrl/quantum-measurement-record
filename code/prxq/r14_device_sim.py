# Simulated experiment for the estimator V_hat = <s_t x_t^model>: n qubits, brickwork of fresh random gates
# (matchgate: exp(-iG), G a random combination of the six Majorana bilinears on two sites; or Haar U(4)),
# `periods` brickwork periods between mid-circuit Z measurements (cyclic site), start |0...0>, T measurements per shot.
# Device: two-qubit depolarising error with probability p2 after every gate, readout flip with probability eps.
# Verifier: (a) ideal state-vector filter fed with the device's record; (b) readout-aware filter (density matrix,
# Bayesian update with the known eps). Output: V_hat / V_law with V_law = 1/(N-1) (matchgate, N = 2n) or 1/(D+1) (Haar).
import sys, json, itertools, numpy as np
I2 = np.eye(2); X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex)
P2 = np.array([np.kron(a, b) for a, b in itertools.product([I2, X, Y, Z], repeat=2)])            # 16 two-qubit Paulis, index 0 = identity
maj = [np.kron(X, I2), np.kron(Y, I2), np.kron(Z, X), np.kron(Z, Y)]
BIL = np.array([1j*maj[a]@maj[b] for a, b in itertools.combinations(range(4), 2)])              # six Hermitian bilinears
def gates(fam, S, r):
    if fam == 'haar':
        A = (r.normal(size=(S, 4, 4))+1j*r.normal(size=(S, 4, 4))); Q, R = np.linalg.qr(A); d = np.diagonal(R, axis1=1, axis2=2)
        return Q*(d/abs(d))[:, None, :]
    G = np.einsum('sk,kab->sab', 0.7*r.normal(size=(S, 6)), BIL); w, V = np.linalg.eigh(G)
    return np.einsum('sab,sb,scb->sac', V, np.exp(-1j*w), V.conj())
def ap(psi, U, i, n):       # apply per-shot 4x4 gates on qubits (i, i+1) of state vectors psi (S, 2^n)
    S = len(psi); return np.einsum('sab,sibj->siaj', U, psi.reshape(S, 2**i, 4, 2**(n-i-2))).reshape(S, -1)
def ap_rho(rho, U, i, n):   # U rho U^dagger on density matrices (S, D, D)
    S = len(rho); D = 2**n
    rho = np.einsum('sab,sibjk->siajk', U, rho.reshape(S, 2**i, 4, 2**(n-i-2), D)).reshape(S, D, D)
    return np.einsum('sab,skibj->skiaj', U.conj(), rho.reshape(S, D, 2**i, 4, 2**(n-i-2))).reshape(S, D, D)
def experiment(fam, n, periods, T, S, p2, eps, aware=False, seed=1):
    r = np.random.default_rng(seed); D = 2**n
    zd = [1-2*((np.arange(D) >> (n-1-a)) & 1) for a in range(n)]                                    # Z_a diagonal (qubit 0 = most significant)
    dev = np.zeros((S, D), complex); dev[:, 0] = 1; ver = dev.copy()
    if aware: rho = np.zeros((S, D, D), complex); rho[:, 0, 0] = 1
    acc, acc_aw, xdev2, xver2, idev = np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S)
    for t in range(T):
        for per in range(periods):
            for off in (0, 1):
                for i in range(off, n-1, 2):
                    U = gates(fam, S, r); ver = ap(ver, U, i, n)
                    if aware: rho = ap_rho(rho, U, i, n)
                    if p2 > 0:
                        e = np.where(r.random(S) < p2, r.integers(1, 16, size=S), 0); U = P2[e]@U
                    dev = ap(dev, U, i, n)
        z = zd[t % n]; x = np.sum(abs(dev)**2*z, 1).clip(-1, 1); s = np.where(r.random(S) < (1+x)/2, 1, -1)   # device outcome
        m = (z[None, :]*s[:, None]) > 0; dev = dev*m; dev /= np.linalg.norm(dev, axis=1, keepdims=True)
        obs = np.where(r.random(S) < eps, -s, s)                                                     # reported outcome
        xv = np.sum(abs(ver)**2*z, 1).clip(-1, 1); acc += obs*xv; xdev2 += x**2; xver2 += xv**2
        pp = ((1+x)/2).clip(1e-15, 1-1e-15); idev += 1+pp*np.log2(pp)+(1-pp)*np.log2(1-pp)
        mv = (z[None, :]*obs[:, None]) > 0; nv = np.sqrt(np.sum(abs(ver*mv)**2, 1)); ok = nv > 1e-9
        ver = np.where(ok[:, None], ver*mv/np.where(ok, nv, 1)[:, None], ver)
        if aware:
            diag = np.real(np.einsum('skk->sk', rho)); xa = np.sum(diag*z, 1).clip(-1, 1); acc_aw += obs*(1-2*eps)*xa
            wgt = np.where(z[None, :]*obs[:, None] > 0, 1-eps, eps)                                   # likelihood of the report given the true parity
            blk = (z[None, :, None] == z[None, None, :])                                             # keep parity-diagonal blocks
            rho = rho*blk*np.sqrt(wgt[:, :, None]*wgt[:, None, :]); rho /= np.real(np.einsum('skk->s', rho))[:, None, None]
    law = 1/(2*n-1) if fam == 'match' else 1/(D+1)
    per = acc/T/law; out = dict(fam=fam, n=n, periods=periods, T=T, S=S, p2=p2, eps=eps, Vhat_over_law=float(per.mean()), se=float(per.std()/np.sqrt(S)),
                               device_V_over_law=float(xdev2.mean()/T/law), fidelity=float(acc.sum()/xver2.sum()), device_I=float(idev.mean()/T), se_I=float((idev/T).std()/np.sqrt(S)))
    if aware: pa = acc_aw/T/law; out.update(Vhat_aware_over_law=float(pa.mean()), se_aware=float(pa.std()/np.sqrt(S)))
    return out
if __name__ == '__main__':
    mode = sys.argv[1]; out = open(sys.argv[2], 'a')
    def go(**k):
        rec = experiment(**k); out.write(json.dumps(rec)+'\n'); out.flush(); print(rec, flush=True)
    if mode == 'depth':      # how many brickwork periods between measurements are needed (ideal device)
        for fam, n in [('match', 6), ('haar', 6)]:
            for periods in [1, 2, 3, 6, 12]: go(fam=fam, n=n, periods=periods, T=24, S=3000, p2=0.0, eps=0.0)
    if mode == 'noise':
        for fam, n, periods in [('match', 6, 6), ('haar', 6, 12)]:
            for p2, eps in [(0, 0), (0.001, 0), (0.003, 0), (0.01, 0), (0, 0.005), (0, 0.01), (0, 0.02), (0.003, 0.01)]:
                go(fam=fam, n=n, periods=periods, T=24, S=4000 if fam == 'match' else 8000, p2=p2, eps=eps)
    if mode == 'law':        # ideal device: V and I for brickwork circuits with fresh gates, for the collapse figure
        for fam, n, periods, S in [('match', 4, 4, 6000), ('match', 6, 6, 6000), ('match', 8, 8, 3000), ('haar', 4, 8, 6000), ('haar', 6, 12, 6000), ('haar', 8, 16, 2500)]:
            go(fam=fam, n=n, periods=periods, T=24, S=S, p2=0.0, eps=0.0)
    if mode == 'aware':
        for fam, n, periods in [('match', 4, 4), ('match', 6, 6)]:
            for p2, eps in [(0, 0.01), (0, 0.02), (0.003, 0.01)]:
                go(fam=fam, n=n, periods=periods, T=24, S=4000 if n == 4 else 600, p2=p2, eps=eps, aware=True)
