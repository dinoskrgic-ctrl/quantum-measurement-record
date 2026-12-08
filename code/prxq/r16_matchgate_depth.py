# How deep must a local matchgate brickwork be between measurements for the free-fermion law V = 1/(N-1)?
# The theorem needs a Haar rotation in SO(N) per step; a brickwork of two-qubit matchgates (Haar SO(4) blocks on four
# neighbouring Majoranas, open chain, fresh in every layer and shot) only approaches it.  Exact Gaussian simulation:
# design error  eps(N, L) = (N-1) V - 1  for L brickwork periods between measurements, n = N/2 qubits.
# Also the one-step estimate from the circuit's single-particle rotation R (r10 formula), averaged over circuits.
import sys, json, numpy as np
def haar_so4(r, shape):
    Q, R = np.linalg.qr(r.normal(size=shape+(4, 4))); Q = Q*np.sign(np.diagonal(R, axis1=-2, axis2=-1))[..., None, :]
    Q[np.linalg.det(Q) < 0, :, 0] *= -1; return Q
def layer(M, Rtot, r, off, n):
    """apply fresh SO(4) blocks on qubit pairs (off, off+1), (off+2, off+3), ...: M -> O M O^T; also accumulate Rtot -> O Rtot."""
    S, N = M.shape[0], M.shape[1]; k = (n-off)//2
    if k == 0: return M, Rtot
    O = haar_so4(r, (S, k)); a, b = 2*off, 2*off+4*k
    M[:, a:b, :] = np.einsum('skij,skjm->skim', O, M[:, a:b, :].reshape(S, k, 4, N)).reshape(S, 4*k, N)
    M[:, :, a:b] = np.einsum('skij,smkj->smki', O, M[:, :, a:b].reshape(S, N, k, 4)).reshape(S, N, 4*k)
    if Rtot is not None: Rtot[:, a:b, :] = np.einsum('skij,skjm->skim', O, Rtot[:, a:b, :].reshape(S, k, 4, N)).reshape(S, 4*k, N)
    return M, Rtot
def run(n, L, S=400, T=None, seed=1, onestep=True):
    N = 2*n; T = T or 3*n; r = np.random.default_rng(seed); M = np.zeros((S, N, N)); Vs, O1 = [], []
    for a in range(n): M[:, 2*a, 2*a+1] = 1; M[:, 2*a+1, 2*a] = -1
    for t in range(T):
        Rtot = np.broadcast_to(np.eye(N), (S, N, N)).copy() if onestep else None
        for p in range(L):
            for off in (0, 1): M, Rtot = layer(M, Rtot, r, off, n)
        a, b = 2*(t % n), 2*(t % n)+1; mab = M[:, a, b].clip(-1, 1)
        if t >= n:
            Vs.append(np.mean(mab**2))
            if onestep:
                ap, bp = 2*((t-1) % n), 2*((t-1) % n)+1; P = Rtot[:, [a, b]][:, :, [ap, bp]]; w = np.linalg.det(P)
                O1.append(np.mean(w**2 + (1-np.sum(P**2, axis=(1, 2))+w**2)/(N-3)))
        s = np.where(r.random(S) < (1+mab)/2, 1.0, -1.0); den = (1+s*mab).clip(1e-12)[:, None, None]; Ma, Mb = M[:, a, :].copy(), M[:, b, :].copy()
        M = M + s[:, None, None]*(-Ma[:, :, None]*Mb[:, None, :] + Mb[:, :, None]*Ma[:, None, :])/den
        M[:, [a, b], :] = 0; M[:, :, [a, b]] = 0; M[:, a, b] = s; M[:, b, a] = -s
    V = np.mean(Vs)*(N-1); se = np.std(Vs)*(N-1)/np.sqrt(len(Vs))*np.sqrt(2)      # steps are weakly correlated; conservative factor
    return dict(n=n, N=N, L=L, S=S, T=T, eps=float(V-1), se=float(np.sqrt(2/(S*len(Vs)))*V), one_step_eps=float(np.mean(O1)*(N-1)-1) if onestep else None)
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); quick = len(sys.argv) > 2 and sys.argv[2] == 'quick'
    for n in ([4, 8] if quick else [4, 8, 16, 32]):
        for L in ([1, 4, 16] if quick else [1, 2, 4, 8, 16, 32, 64, 128]):
            if L > (4*n if n <= 16 else 2*n): continue
            rec = run(n, L, S=(300 if quick else (1500 if n <= 8 else (800 if n == 16 else 400))), T=3*n if n <= 16 else 2*n+8)
            out.write(json.dumps(rec)+'\n'); out.flush(); print(rec, flush=True)
