# E3: fixed (Floquet) matchgate brickwork. Is the failure of the free law localisation? Compare disordered vs clean circuits.
# usage: python -I e3_fixed_match.py kind n L draws   kind: dis (independent SO(4) per block) | clean (one block everywhere)
import sys, json, numpy as np
kind, n, L, draws = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); N = 2*n
def so4(r):
    Q, R = np.linalg.qr(r.normal(size=(4, 4))); Q = Q*np.sign(np.diag(R))
    if np.linalg.det(Q) < 0: Q[:, 0] *= -1
    return Q
def Rcirc(seed):
    r = np.random.default_rng(seed); R = np.eye(N); g0 = so4(r)
    lay = []
    for off in (0, 1):
        O = np.eye(N)
        for i in range(off, n-1, 2): O[2*i:2*i+4, 2*i:2*i+4] = g0 if kind.startswith('clean') else so4(r)
        lay.append(O)
    P = lay[1]@lay[0]
    return np.linalg.matrix_power(P, L)
def Vrate(R, seed, S=600, T=None):
    T = T or 8*n; r = np.random.default_rng(seed+777); M = np.zeros((S, N, N)); Vs = []
    for a in range(n): M[:, 2*a, 2*a+1] = 1; M[:, 2*a+1, 2*a] = -1
    for t in range(T):
        if kind.endswith('Z'):
            th = r.uniform(0, 2*np.pi, n); c, sn = np.cos(th), np.sin(th); Rz = np.zeros((N, N))
            for q in range(n): Rz[2*q:2*q+2, 2*q:2*q+2] = [[c[q], -sn[q]], [sn[q], c[q]]]
            Rs = Rz@R; M = Rs@M@Rs.T
        else: M = R@M@R.T
        a, b = 2*(t % n), 2*(t % n)+1; mab = M[:, a, b].clip(-1, 1)
        if t >= 3*n: Vs.append(np.mean(mab**2))
        s = np.where(r.random(S) < (1+mab)/2, 1.0, -1.0); den = (1+s*mab).clip(1e-12)[:, None, None]; Ma, Mb = M[:, a, :].copy(), M[:, b, :].copy()
        M = M + s[:, None, None]*(-Ma[:, :, None]*Mb[:, None, :] + Mb[:, :, None]*Ma[:, None, :])/den
        M[:, [a, b], :] = 0; M[:, :, [a, b]] = 0; M[:, a, b] = s; M[:, b, a] = -s
    return np.mean(Vs)*(N-1)
for s in range(1, draws+1):
    R = Rcirc(s); w, v = np.linalg.eig(R); ipr = np.mean(np.sum(abs(v)**4, 0))*N   # 1 = fully extended scale, N = localised on one site
    print(json.dumps(dict(kind=kind, n=n, L=L, seed=s, V_Nm1=float(Vrate(R, s)), ipr_times_N=float(ipr))), flush=True)
