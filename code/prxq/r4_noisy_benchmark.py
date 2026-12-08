# Noisy free-fermion "record benchmark": the device runs SYK2-type Gaussian dynamics with noise; the verifier runs the
import os
# ideal Gaussian filter on the device's record and computes V_hat = <s_t x_t> (x_t = model bias) and I_hat (log-loss).
# Noise: readout flip prob eps; coherent gate error: each step the device applies R_dev = R expm(delta*A_t), A_t random antisym.
import sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core')); import gauss as G
def update(M, a, b, s):
    mab = M[:, a, b]; den = (1+s*mab)[:, None, None]; Ma, Mb = M[:, a, :].copy(), M[:, b, :].copy()
    M = M + s[:, None, None]*(-Ma[:, :, None]*Mb[:, None, :] + Mb[:, :, None]*Ma[:, None, :])/den
    M[:, [a, b], :] = 0; M[:, :, [a, b]] = 0; M[:, a, b] = s; M[:, b, a] = -s; return M
def run(N, eps, delta, seed=1, nseq=200, T=None):
    R = G.R_of(N, seed, 0.5); Q = N//2; T = T or max(800, 40*Q); r = np.random.default_rng(seed+3)
    Md = np.zeros((nseq, N, N)); Mm = np.zeros((nseq, N, N)); lin = []; logl = []; Vtrue = []
    for t in range(T):
        if delta > 0:
            A = r.normal(size=(N, N)); A = (A-A.T)/np.sqrt(2*N); Rd = R@G.expm_antisym(delta*A)
        else: Rd = R
        Md = Rd@Md@Rd.T; Mm = R@Mm@R.T; a, b = 2*(t % Q), 2*(t % Q)+1
        pd = ((1+Md[:, a, b])/2).clip(1e-12, 1-1e-12); s_true = np.where(r.random(nseq) < pd, 1.0, -1.0)
        s_obs = np.where(r.random(nseq) < eps, -s_true, s_true)
        x = Mm[:, a, b].clip(-1+1e-9, 1-1e-9)
        if t >= T//2:
            lin.append(np.mean(s_obs*x)); logl.append(np.mean(1+np.log2((1+s_obs*x)/2))); Vtrue.append(np.mean(Md[:, a, b]**2))
        Md = update(Md, a, b, s_true); Mm = update(Mm, a, b, s_obs)
    return np.mean(lin), np.mean(logl), np.mean(Vtrue)
for N in [16, 32, 64]:
    for eps, delta in [(0, 0), (0.01, 0), (0.05, 0), (0, 0.05), (0, 0.15), (0.01, 0.05)]:
        lin, logl, Vt = run(N, eps, delta)
        print(f"N={N:3d} eps={eps:.2f} delta={delta:.2f}: V_hat*(N-1)={lin*(N-1):.3f}  I_hat*2ln2*(N-1)={logl*2*np.log(2)*(N-1):+.3f}  device V*(N-1)={Vt*(N-1):.3f}", flush=True)
