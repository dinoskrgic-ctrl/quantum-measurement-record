# G2: free-fermion two-point share. Record correlator c_l = E[s_t s_{t-l}] from the averaged (dephased) Majorana dynamics.
import os
# Sum-rule estimate: bilinear weight F=||X||_F^2 starts at 2, is conserved by rotations, and is lost only at measurements,
# where a generic X loses 4(N-2)/(N(N-1)) of F while the measured entry has E[c^2] = F/(N(N-1)). Hence sum_l c_l^2 ~ 2/(4(N-2)).
# With V = E[x^2] = 1/(N-1) (Gaussian-Haar), linear share ~ (N-1)/(2(N-2)) -> 1/2.
import sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core')); import gauss as G
def ortho_group_rvs(N, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(N, N))); return q*np.sign(np.diag(r))
def corr_and_loss(R, L, a=0):
    N = len(R); Q = N//2; X = np.zeros((N, N)); X[2*a, 2*a+1] = 1; X[2*a+1, 2*a] = -1; c = []; loss = []
    for l in range(1, L+1):
        X = R@X@R.T; k = (a+l) % Q; i, j = 2*k, 2*k+1; c.append(X[i, j])
        pr = np.zeros(N, bool); pr[[i, j]] = True; Xn = X*(pr[:, None] == pr[None, :]); loss.append((X**2).sum()-(Xn**2).sum()); X = Xn
    return np.array(c), np.array(loss), (X**2).sum()
def linR2(Gm, L, Q):
    out = []
    for a in range(Q):
        times = list(range(-L, 0))
        def C(t1, t2):
            if t1 > t2: t1, t2 = t2, t1
            return Gm[(a+t1) % Q, t2-t1]
        S = np.array([[C(t1, t2) for t2 in times] for t1 in times]); cv = np.array([C(t1, 0) for t1 in times])
        out.append((cv@np.linalg.solve(S, cv), (cv**2).sum()))
    return np.mean(out, 0)
mode = sys.argv[1] if len(sys.argv) > 1 else 'syk2'
for N in [8, 12, 16, 24, 32, 48, 64, 96]:
    Q = N//2; L = 6*N; rows = []
    for seed in range(1, 7):
        if mode == 'syk2': R = G.R_of(N, seed, 0.5)
        elif mode == 'syk2dt2': R = G.R_of(N, seed, 2.0)
        elif mode == 'syk2dt01': R = G.R_of(N, seed, 0.1)
        else: R = ortho_group_rvs(N, seed)
        sc2, sl, rem = [], [], []
        for a in range(Q):
            c, loss, r_ = corr_and_loss(R, L, a); sc2.append((c**2).sum()); sl.append(loss.sum()); rem.append(r_)
        Gm = G.record_corr(R, L); r2, s2 = linR2(Gm, L, Q)
        rows.append((np.mean(sc2), np.mean(sl), np.mean(rem), r2))
    sc2, sl, rem, r2 = np.mean(rows, 0)
    V = 1/(N-1); pred = 1/(2*(N-2))
    print(f"{mode} N={N:3d}  sum c^2*(N-2)*2={sc2*2*(N-2):.3f}  [sum c^2]/[loss/(4(N-2))]={sc2/(sl/(4*(N-2))):.3f}  "
          f"left F={rem:.2e}  R2/V={r2/V*100:.1f}%  sumc2/V={sc2/V*100:.1f}%  pred={(N-1)/(2*(N-2))*100:.1f}%", flush=True)
