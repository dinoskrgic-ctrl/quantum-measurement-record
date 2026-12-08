# What a noisy device's record can actually predict.  r14 unravels the depolarising noise into random Pauli errors and follows
# one pure state per shot; a bias computed from that state is conditioned on the hidden error history, which no observer has.
# Here the device is the density matrix conditioned ON THE REPORTED RECORD ONLY:
#   two-qubit depolarising channel after every gate, rho -> (1 - lam) rho + lam Tr_pair(rho) x 1/4, lam = 16 p2/15
#   (the same channel as a uniformly random non-identity Pauli with probability p2);
#   readout flip eps: the reported bit o has probability q = (1-eps) p_o + eps p_{-o}, and the state is updated with the
#   Bayesian mixture (1-eps) P_o rho P_o + eps P_{-o} rho P_{-o}.
# Outputs per setting:
#   V_dev  = E[x_dev^2], x_dev = bias of the next reported bit given the reported record (true predictability of the device),
#   I_dev  = E[1 - H2(q)],
#   V_hat  = E[o * x_model] for the ideal noiseless verifier fed with the reported record (the estimator of r14),
#   V_mod  = E[x_model^2] along the device's records.   All divided by the ideal law V = 1/(m+1).
import sys, json, itertools, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r14_device_sim import gates, ap, ap_rho
def depol(rho, i, n, lam):
    if lam == 0: return rho
    S = len(rho); a, r = 2**i, 2**(n-i-2); D = 2**n
    t = rho.reshape(S, a, 4, r, a, 4, r); red = np.einsum('siajkal->sijkl', t)                       # trace over the pair
    mix = np.einsum('sijkl,ab->siajkbl', red, np.eye(4)/4).reshape(S, D, D)
    return (1-lam)*rho + lam*mix
def experiment(fam, n, periods, T, S, p2, eps, seed=1):
    r = np.random.default_rng(seed); D = 2**n; lam = 16*p2/15
    zd = [1-2*((np.arange(D) >> (n-1-a)) & 1) for a in range(n)]
    rho = np.zeros((S, D, D), complex); rho[:, 0, 0] = 1; ver = np.zeros((S, D), complex); ver[:, 0] = 1
    vdev, idev, vhat, vmod = np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S)
    for t in range(T):
        for per in range(periods):
            for off in (0, 1):
                for i in range(off, n-1, 2):
                    U = gates(fam, S, r); ver = ap(ver, U, i, n); rho = depol(ap_rho(rho, U, i, n), i, n, lam)
        z = zd[t % n]; diag = np.real(np.einsum('skk->sk', rho)); x = np.sum(diag*z, 1).clip(-1, 1)   # bias of the true parity
        xo = (1-2*eps)*x; q = ((1+xo)/2).clip(1e-15, 1-1e-15)                                         # reported bit
        o = np.where(r.random(S) < q, 1, -1)
        vdev += xo**2; idev += 1+q*np.log2(q)+(1-q)*np.log2(1-q)
        xv = np.sum(abs(ver)**2*z, 1).clip(-1, 1); vhat += o*xv; vmod += xv**2
        w = np.where(z[None, :]*o[:, None] > 0, 1-eps, eps); blk = (z[None, :, None] == z[None, None, :])
        rho = rho*blk*np.sqrt(w[:, :, None]*w[:, None, :]); rho /= np.real(np.einsum('skk->s', rho))[:, None, None]
        mv = (z[None, :]*o[:, None]) > 0; nv = np.sqrt(np.sum(abs(ver*mv)**2, 1)); ok = nv > 1e-9
        ver = np.where(ok[:, None], ver*mv/np.where(ok, nv, 1)[:, None], ver)
    m = 2*n-2 if fam == 'match' else D; law = 1/(m+1); se = lambda v: float((v/T/law).std()/np.sqrt(S))
    return dict(fam=fam, n=n, periods=periods, T=T, S=S, p2=p2, eps=eps, m=m, Vdev=float(vdev.mean()/T/law), se_Vdev=se(vdev),
                Vhat=float(vhat.mean()/T/law), se_Vhat=se(vhat), Vmod=float(vmod.mean()/T/law), Idev=float(idev.mean()/T), se_Idev=float((idev/T).std()/np.sqrt(S)),
                purity=float(np.real(np.einsum('sij,sji->s', rho, rho)).mean()))
if __name__ == '__main__':
    mode = sys.argv[1]; out = open(sys.argv[2], 'a')
    def go(**k):
        rec = experiment(**k); out.write(json.dumps(rec)+'\n'); out.flush(); print(rec, flush=True)
    grid = [(0, 0), (0.001, 0), (0.003, 0), (0.01, 0), (0, 0.005), (0, 0.01), (0, 0.02), (0.003, 0.01)]
    if mode == 'n4':
        for fam, periods in [('match', 4), ('haar', 8)]:
            for p2, eps in grid: go(fam=fam, n=4, periods=periods, T=24, S=6000, p2=p2, eps=eps)
    if mode == 'match6':
        for p2, eps in grid: go(fam='match', n=6, periods=6, T=24, S=500, p2=p2, eps=eps)
    if mode == 'haar6':
        for p2, eps in [(0, 0), (0.001, 0), (0.003, 0), (0, 0.01)]: go(fam='haar', n=6, periods=12, T=24, S=500, p2=p2, eps=eps)
    if mode == 'quick':
        for p2, eps in [(0, 0), (0.003, 0), (0, 0.01)]: go(fam='match', n=4, periods=4, T=12, S=1500, p2=p2, eps=eps)
