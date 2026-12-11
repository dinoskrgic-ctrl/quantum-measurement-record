"""One-step prediction (Eq. onestep of the paper, Sec. IV B) for fixed Haar brickwork circuits, per circuit.

    V_1 (D+1) = (D+1)/(D+2) * [ 1 + mean_a F_a + D * mean_a c_a^2 ]

with, for the measurement of qubit a after the measurement of qubit b = a-1 mod n and W = U_F^L in between,

    c_a = Tr[ Z_b W^+ Z_a W ] / D            (correlator of consecutive outcomes)
    F_a = Tr[ Z_b O Z_b O ] / D,  O = W^+ Z_a W   (out-of-time-order correlator)

No 2^n x 2^n matrix is built:
  c  : m_a(x) = <x| W^+ Z_a W |x> for K computational basis states x (all of them if K >= D, then exact; a random
       subset without replacement otherwise), c_a = mean_x z_b(x) m_a(x). The sampling bias of c^2 is subtracted.
  F  : <r| Z_b O Z_b O |r> for nvec Haar-random states r (error about 1/sqrt(D) per state and qubit).

Usage
  python contrib/onestep.py check                      # kernel and estimators against dense matrices, n = 6, 8, 10
  python contrib/onestep.py run N S0 S1 [--mult 1,2,4] [--K 4096] [--nvec 4] [--workers 2] [--out FILE]
  python contrib/onestep.py scan N S0 S1 [--lmax 4n] [--K 1024] [--workers 2] [--out FILE]      # c only, every depth 1..lmax
  python contrib/onestep.py scanotoc N S0 S1 [--nvec0 NVEC] [--out FILE]                         # OTOC term at L = 2n and 4n for scanned circuits
  python contrib/onestep.py extend N SEED N2MAX --side left|right [--K 2048]                     # same end gates in longer chains: end-pair correlator
  python contrib/onestep.py extendsim N SEED N2 --side left|right [--mult 2] [--workers W]       # full simulation of one extended circuit
  python contrib/onestep.py ringsim N S0 S1 [--mult 2] [--workers W]                             # full simulation of ring circuits (gate on (n-1, 0) added)
  Add --ring to run, scan, scanotoc, table, scantable to treat ring circuits (files *_ring_haar.jsonl).
  python contrib/onestep.py scantable                  # distribution of D<c^2> over the scanned circuits
  python contrib/onestep.py figure                     # figs/fig_onestep.pdf
  python contrib/onestep.py table                      # prediction against the simulated V(D+1), all stored circuits
"""
import os, sys, json, time, ctypes, hashlib, subprocess, argparse
import numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import svsim
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(DATA, 'onestep_haar.jsonl'); SCAN = os.path.join(DATA, 'onestep_scan_haar.jsonl'); SCANF = os.path.join(DATA, 'onestep_scan_otoc_haar.jsonl')
PROF = os.path.join(DATA, 'onestep_profile_haar.jsonl'); RINGSIM = os.path.join(DATA, 'ring_haar_2026-12-09.jsonl'); RINGREP = os.path.join(DATA, 'ring_repeats_haar.jsonl'); FAM = ['haar']; SUMM = ['onestep_summary.json', 'onestep_scan_summary.json']
def set_ring():
    """Switch every mode to ring circuits (gate on (n-1, 0) added) and to the files *_ring*."""
    global OUT, SCAN, SCANF, PROF
    RING[0] = True; FAM[0] = 'haar_ring'; OUT, SCAN, SCANF, PROF = (x.replace('_haar.jsonl', '_ring_haar.jsonl') for x in (OUT, SCAN, SCANF, PROF))
    SUMM[0], SUMM[1] = 'onestep_ring_summary.json', 'onestep_ring_scan_summary.json'

# ------------------------------------------------------------------ kernel
_F = {}
def _lib():
    if 'lib' not in _F:
        src = os.path.join(HERE, 'corr_kernel.c')
        tag = hashlib.sha1(open(src, 'rb').read() + open(os.path.join(HERE, 'sv_kernel.c'), 'rb').read()).hexdigest()[:10]
        bdir = os.path.join(HERE, 'build'); os.makedirs(bdir, exist_ok=True); out = os.path.join(bdir, 'corr_kernel_%s.so' % tag)
        if not os.path.exists(out):
            cc = os.environ.get('CC', 'cc'); tmp = out + '.tmp%d' % os.getpid()
            base = [cc, '-O3', '-ffp-contract=fast', '-fno-math-errno', '-shared', '-fPIC', '-I', HERE, src, '-o', tmp, '-lm']
            for extra in (['-mcpu=native'], ['-march=native'], []):
                if subprocess.run(base[:1] + extra + base[1:], capture_output=True).returncode == 0: break
            else: raise RuntimeError('could not compile corr_kernel.c')
            os.replace(tmp, out)
        lib = ctypes.CDLL(out); dp = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS'); ip = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS'); ci = ctypes.c_int
        lib.evolve_z.argtypes = [dp, ci, dp, ip, ci, ci, ctypes.c_void_p]; lib.evolve_z.restype = ci
        lib.run_traj_any.argtypes = [dp, ci, dp, ip, ci, ci, ci, dp, dp]; lib.run_traj_any.restype = ci
        _F['lib'] = lib
    return _F['lib']
def kernel(): return _lib().evolve_z

def pack(gates):
    garr = np.ascontiguousarray(np.stack([G for _, G in gates]).astype(complex)).view(np.float64).reshape(-1)
    return garr, np.array([i for i, _ in gates], np.int32)

def inverse(gates):
    """Gate list of the inverse period."""
    return [(i, G.conj().T) for i, G in reversed(gates)]

def evolve(psi, n, packed, L, z=None):
    """psi: complex128 (2^n,), C-contiguous, evolved in place by L periods. z: float64 (n,) to receive <Z_a>, or None."""
    garr, gq = packed
    rc = kernel()(psi.view(np.float64), n, garr, gq, len(gq), L, None if z is None else z.ctypes.data)
    if rc: raise MemoryError('corr_kernel: allocation failed')

def zsigns(n, idx):
    """z[k, a] = +1 if bit a of idx[k] is 0 (qubit 0 = most significant bit)."""
    idx = np.asarray(idx, np.int64)
    return 1.0 - 2.0*((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1)

def zapply(psi, n, a):
    out = psi.reshape(2**a, 2, -1).copy(); out[:, 1, :] *= -1
    return out.reshape(-1)

# ------------------------------------------------------------------ open chain or ring
RING = [False]
def _haar(r):
    A = r.normal(size=(4, 4)) + 1j*r.normal(size=(4, 4)); q, R = np.linalg.qr(A); return q*(np.diag(R)/abs(np.diag(R)))

def ring_gates(n, seed):
    """haar_gates(n, seed) plus one Haar gate on the qubits (n-1, 0) in the second layer (n even), drawn from
    default_rng(5*10**6 + seed). Its 4x4 matrix is in the basis |q_{n-1} q_0>. In the gate list its qubit is -1."""
    assert n % 2 == 0; gates, n1 = svsim.haar_gates(n, seed)
    return gates + [(-1, _haar(np.random.default_rng(5*10**6 + seed)))], n1

def circuit(n, seed): return ring_gates(n, seed) if RING[0] else svsim.haar_gates(n, seed)

def dense_unitary(n, gates):
    """2^n x 2^n matrix of one period (small n only; for checks)."""
    D = 2**n; U = np.eye(D, dtype=complex)
    for i, G in gates:
        if i >= 0: U = svsim.apply_gate_np(U.T.copy(), n, i, G).T          # the rows of U.T are the columns of U
        else: U = np.einsum('xyab,bmac->ymxc', G.reshape(2, 2, 2, 2), U.reshape(2, D//4, 2, D)).reshape(D, D)
    return U

def run_any(psi, n, gates, L, u, workers=2):
    """Cyclic protocol for any gate list (ring included). psi (nseq, 2^n) complex128 is overwritten. Returns p (nseq, T)."""
    f = _lib().run_traj_any; T, nseq = u.shape; garr, gq = pack(gates); ut = np.ascontiguousarray(u.T); P = np.empty((nseq, T)); flat = psi.view(np.float64)
    def one(j):
        if f(flat[j], n, garr, gq, len(gq), L, T, ut[j], P[j]): raise MemoryError('corr_kernel: allocation failed')
    if workers == 1:
        for j in range(nseq): one(j)
    else:
        with ThreadPoolExecutor(workers) as ex: list(ex.map(one, range(nseq)))
    return P

def ringsim(n, s0, s1, mult, workers, out, toff=1000):
    """Full simulation with the standard settings (500 trajectories, max(300, 30 n) measurements, random stream of e1_floquet.run)
    of ring circuits at L = mult * n. toff other than 1000 gives independent trajectories of the same circuit (repeats)."""
    done = {(r['n'], r['seed'], r['L'], r.get('toff', 1000)) for r in jl(out)}; L = int(round(mult*n)); T = max(300, 30*n)
    for seed in range(s0, s1 + 1):
        if (n, seed, L, toff) in done: continue
        t = time.time(); gates, n1 = ring_gates(n, seed); psi, u = svsim.e1_stream(n, seed, 500, T, toff); P = run_any(psi, n, gates, L, u, workers)
        rec = dict(fam='haar_ring', n=n, L=L, mode='cyc', seed=seed); rec.update({k: (float(v) if np.isscalar(v) else v) for k, v in svsim.stats(P, n).items()})
        rec.update(nseq=500, T=T, toff=toff, backend='c', dtype='c128', seconds=round(time.time() - t, 1))
        with open(out, 'a') as f: f.write(json.dumps(rec) + '\n')
        print('ring n = %d seed %d L = %d toff %d: V(D+1) = %.4f +- %.4f  (%.0f s)' % (n, seed, L, toff, rec['V_ratio'], rec['V_err'], rec['seconds']), flush=True)

# ------------------------------------------------------------------ estimators
def consecutive_c(n, gates, depths, K=4096, rng=None, workers=2):
    """Returns dict depth -> (c2, c2_err, C) with C[a, b] = Tr[Z_b W^+ Z_a W]/D (estimate), c2 = mean_a C[a, a-1]^2
    with the sampling bias removed, c2_err its sampling error (zero if all basis states are used)."""
    D = 2**n; depths = sorted(depths); packed = pack(gates)
    exact = K >= D
    idx = np.arange(D) if exact else (rng or np.random.default_rng(0)).choice(D, K, replace=False)
    K = len(idx); M = np.empty((len(depths), K, n))
    def one(k):
        psi = np.zeros(D, complex); psi[idx[k]] = 1; prev = 0; z = np.empty(n)
        for j, L in enumerate(depths):
            evolve(psi, n, packed, L - prev, z); M[j, k] = z; prev = L
    if workers == 1:
        for k in range(K): one(k)
    else:
        with ThreadPoolExecutor(workers) as ex: list(ex.map(one, range(K)))
    zs = zsigns(n, idx); out = {}
    b = (np.arange(n) - 1) % n
    for j, L in enumerate(depths):
        C = M[j].T@zs/K                                    # C[a, b]
        prod = M[j]*zs[:, b]                               # (K, n): z_b(x) m_a(x), b = a-1
        c = prod.mean(0)
        if exact: c2a = c**2; err = 0.0
        else:
            v = prod.var(0, ddof=1)/K*(1 - K/D)            # variance of c_a (sampling without replacement)
            c2a = c**2 - v; err = float(np.sqrt(np.sum(4*c**2*v + 2*v**2))/n)
        out[L] = (float(c2a.mean()), err, C, c2a)
    return out

def otoc(n, gates, L, nvec=4, rng=None):
    """F_a = Tr[Z_b O Z_b O]/D, O = W^+ Z_a W, b = a-1 mod n, W = U_F^L. Returns (mean over a and vectors, error of that mean
    from the scatter between vectors, per-qubit means)."""
    D = 2**n; rng = rng or np.random.default_rng(0); fw = pack(gates); bw = pack(inverse(gates)); Fs = np.empty((nvec, n))
    for v in range(nvec):
        r = rng.normal(size=D) + 1j*rng.normal(size=D); r /= np.linalg.norm(r)
        phi = r.copy(); evolve(phi, n, fw, L)
        for a in range(n):
            b = (a - 1) % n
            u = zapply(phi, n, a); evolve(u, n, bw, L)                       # O r
            chi = zapply(r, n, b); evolve(chi, n, fw, L); w = zapply(chi, n, a); evolve(w, n, bw, L)   # O Z_b r
            Fs[v, a] = np.real(np.vdot(w, zapply(u, n, b)))
    m = Fs.mean(1)
    return float(m.mean()), (float(m.std(ddof=1)/np.sqrt(nvec)) if nvec > 1 else float('nan')), Fs.mean(0)

def prediction(n, F, c2):
    D = 2.0**n
    return (D + 1)/(D + 2)*(1 + F + D*c2)

# ------------------------------------------------------------------ dense reference (small n)
def dense_reference(n, seed, L, ring=False):
    D = 2**n
    if ring: U = dense_unitary(n, ring_gates(n, seed)[0]); zd = zsigns(n, np.arange(D)).T
    else:
        sys.path.insert(0, os.path.join(HERE, '..', 'code', 'prxq')); import g1_circuits as g1
        U, Zs = g1.floquet('haar', n, seed); zd = np.array([np.real(np.diag(z)) for z in Zs])
    W = np.linalg.matrix_power(U, L); A = abs(W)**2
    C = zd@A@zd.T/D                                        # C[a, b] = sum_{y,x} z_a(y) |W[y,x]|^2 z_b(x) / D
    F = np.empty(n)
    for a in range(n):
        b = (a - 1) % n; O = W.conj().T@(zd[a][:, None]*W)
        F[a] = np.real(np.sum(zd[b][:, None]*zd[b][None, :]*O*O.T))/D
    c = np.array([C[a, (a - 1) % n] for a in range(n)])
    return C, F, c

def check():
    ok = True
    for n, seed, L in ((6, 1, 6), (8, 2, 8), (8, 2, 16), (10, 12, 10), (10, 12, 20)):
        gates, _ = svsim.haar_gates(n, seed); D = 2**n
        C0, F0, c0 = dense_reference(n, seed, L)
        res = consecutive_c(n, gates, [L], K=D, workers=1)[L]
        dC = abs(res[2] - C0).max()
        sub = consecutive_c(n, gates, [L], K=D//4, rng=np.random.default_rng(5), workers=1)[L]
        nv = 64 if n <= 8 else 16
        Fm, Fe, Fa = otoc(n, gates, L, nvec=nv, rng=np.random.default_rng(7))
        # inverse circuit: W^+ W = 1
        r = np.random.default_rng(3).normal(size=D) + 0j; r /= np.linalg.norm(r); s = r.copy()
        evolve(s, n, pack(gates), L); evolve(s, n, pack(inverse(gates)), L); dinv = abs(s - r).max()
        print('n = %2d seed %2d L = %2d: max |C - C_dense| = %.1e;  D<c^2> exact %.5f, from a quarter of the basis states %.5f +- %.5f;'
              '  <F> dense %+.5f, %d random states %+.5f +- %.5f;  |W^+ W r - r| = %.1e;  prediction %.4f'
              % (n, seed, L, dC, D*np.mean(c0**2), D*sub[0], D*sub[1], F0.mean(), nv, Fm, Fe, dinv, prediction(n, F0.mean(), np.mean(c0**2))))
        ok &= dC < 1e-12 and dinv < 1e-12 and abs(D*sub[0] - D*np.mean(c0**2)) < 5*D*sub[1] + 1e-12 and abs(Fm - F0.mean()) < 5*Fe
    for n, seed, L in ((6, 3, 12), (8, 5, 16)):                                   # ring: gate on (n-1, 0)
        gates, _ = ring_gates(n, seed); D = 2**n; U = dense_unitary(n, gates); du = abs(U.conj().T@U - np.eye(D)).max()
        r = np.random.default_rng(4).normal(size=D) + 1j*np.random.default_rng(5).normal(size=D); r /= np.linalg.norm(r); s = r.copy()
        evolve(s, n, pack(gates), L); dev = abs(s - np.linalg.matrix_power(U, L)@r).max()
        evolve(s, n, pack(inverse(gates)), L); dinv = abs(s - r).max()
        C0, F0, c0 = dense_reference(n, seed, L, ring=True); res = consecutive_c(n, gates, [L], K=D, workers=1)[L]; dC = abs(res[2] - C0).max()
        Fm, Fe, Fa = otoc(n, gates, L, nvec=64, rng=np.random.default_rng(7))
        print('ring n = %d seed %d L = %d: |U^+U - 1| = %.1e;  kernel against dense U^L r: %.1e;  |W^+ W r - r| = %.1e;  max |C - C_dense| = %.1e;  <F> dense %+.5f, 64 random states %+.5f +- %.5f'
              % (n, seed, L, du, dev, dinv, dC, F0.mean(), Fm, Fe))
        ok &= du < 1e-12 and dev < 1e-12 and dinv < 1e-12 and dC < 1e-12 and abs(Fm - F0.mean()) < 5*Fe
    for n, seed, L in ((8, 2, 16), (10, 12, 20)):                                 # general trajectory routine against the production kernel (open chain)
        gates, n1 = svsim.haar_gates(n, seed); psi, u = svsim.e1_stream(n, seed, 40, 60, 1000); psi2 = psi.copy()
        P1 = svsim.run_c(psi, n, gates, n1, L, u, workers=1); P2 = run_any(psi2, n, gates, L, u, workers=1); dP = abs(P1 - P2).max()
        print('trajectories n = %d seed %d L = %d: run_traj_any against sv_kernel, 40 trajectories, 60 measurements: max |dp| = %.1e, final states %.1e' % (n, seed, L, dP, abs(psi - psi2).max()))
        ok &= dP < 1e-11
    for n, seed, L in ((6, 3, 12),):                                              # ring trajectories against a dense-matrix simulation
        gates, _ = ring_gates(n, seed); D = 2**n; W = np.linalg.matrix_power(dense_unitary(n, gates), L); psi, u = svsim.e1_stream(n, seed, 20, 30, 1000); ref = psi.copy()
        P2 = run_any(psi, n, gates, L, u, workers=1); P1 = np.empty_like(P2); zs = zsigns(n, np.arange(D))
        for t in range(u.shape[0]):
            ref = ref@W.T; m = zs[:, t % n] > 0; pr = np.sum(abs(ref[:, m])**2, 1); P1[:, t] = pr
            keep = u[t] < pr.clip(1e-13, 1 - 1e-13); ref = np.where(keep[:, None], ref*m, ref*(~m)); ref /= np.linalg.norm(ref, axis=1, keepdims=True)
        print('ring trajectories n = %d seed %d L = %d against dense matrices: max |dp| = %.1e' % (n, seed, L, abs(P1 - P2).max()))
        ok &= abs(P1 - P2).max() < 1e-11
    print('check passed' if ok else 'CHECK FAILED'); return ok

# ------------------------------------------------------------------ runs
def jl(path): return [json.loads(l) for l in open(path)] if os.path.exists(path) else []

def run(n, s0, s1, mults, K, nvec, workers, out, with_otoc=True):
    done = {(r['n'], r['seed'], r['L']) for r in jl(out)}; D = 2**n
    for seed in range(s0, s1 + 1):
        depths = [int(round(m*n)) for m in mults]; depths = [L for L in depths if (n, seed, L) not in done]
        if not depths: continue
        t = time.time(); gates, _ = circuit(n, seed)
        cc = consecutive_c(n, gates, depths, K=K, rng=np.random.default_rng(10**6 + seed), workers=workers)
        with open(out, 'a') as f:
            for L in depths:
                c2, c2e, C, c2a = cc[L]; rec = dict(fam=FAM[0], n=n, seed=seed, L=L, K=min(K, D), exact_c=bool(K >= D), Dc2=D*c2, Dc2_err=D*c2e,
                                                    Dc2_per_qubit=[round(float(x), 6) for x in D*c2a])
                if with_otoc:
                    Fm, Fe, Fa = otoc(n, gates, L, nvec=nvec, rng=np.random.default_rng(2*10**6 + seed))
                    rec.update(F=Fm, F_err=Fe, nvec=nvec, pred=prediction(n, Fm, c2), pred_err=float(np.hypot(Fe, D*c2e)))
                rec['seconds'] = round(time.time() - t, 1)
                f.write(json.dumps(rec) + '\n'); f.flush()
                print('n = %d seed %d L = %d: D<c^2> = %.4f +- %.4f' % (n, seed, L, D*c2, D*c2e)
                      + ('  <F> = %+.4f +- %.4f  prediction %.4f' % (Fm, Fe, rec['pred']) if with_otoc else ''), flush=True)

def scan(n, s0, s1, lmax, K, workers, out):
    """D mean_a c_a^2 at every depth 1..lmax, one line per circuit. No OTOC: at L >= 2n it is below 3e-3 in all runs of `run`."""
    done = {(r['n'], r['seed']) for r in jl(out) if r['lmax'] >= lmax}; D = 2**n
    for seed in range(s0, s1 + 1):
        if (n, seed) in done: continue
        t = time.time(); gates, _ = circuit(n, seed); depths = list(range(1, lmax + 1))
        cc = consecutive_c(n, gates, depths, K=K, rng=np.random.default_rng(10**6 + seed), workers=workers)
        rec = dict(fam=FAM[0], n=n, seed=seed, lmax=lmax, K=min(K, D), exact_c=bool(K >= D),
                   Dc2=[round(D*cc[L][0], 6) for L in depths], Dc2_err=[round(D*cc[L][1], 6) for L in depths],
                   top_pair={str(L): [int(np.argmax(cc[L][3])), round(float(D*cc[L][3].max()), 5)] for L in (n, 2*n, 3*n, 4*n) if L <= lmax},
                   seconds=round(time.time() - t, 1))
        with open(out, 'a') as f: f.write(json.dumps(rec) + '\n')
        print('n = %d seed %d: D<c^2> at L = 2n: %.4f +- %.4f%s  (%.0f s)' % (n, seed, rec['Dc2'][2*n-1], rec['Dc2_err'][2*n-1],
              ('; at 4n: %.4f +- %.4f' % (rec['Dc2'][4*n-1], rec['Dc2_err'][4*n-1])) if lmax >= 4*n else '', rec['seconds']), flush=True)

def default_nvec(n):
    """Random states for the OTOC so that the error of mean_a F_a is about 1.5e-3 or less (it is about 1/sqrt(n D) per state)."""
    return int(max(2, np.ceil(1/(n*2.0**n*1.5e-3**2))))

def scan_otoc(n, s0, s1, nvec, out):
    """mean_a F_a at L = 2n and 4n for the circuits of `scan`, one line per circuit and depth."""
    done = {(r['n'], r['seed'], r['L']) for r in jl(out)}; nvec = nvec or default_nvec(n)
    for seed in range(s0, s1 + 1):
        gates, _ = circuit(n, seed)
        for L in (2*n, 4*n):
            if (n, seed, L) in done: continue
            t = time.time(); Fm, Fe, Fa = otoc(n, gates, L, nvec=nvec, rng=np.random.default_rng(2*10**6 + seed))
            rec = dict(fam=FAM[0], n=n, seed=seed, L=L, F=Fm, F_err=Fe, nvec=nvec, F_top=[int(np.argmax(abs(Fa))), round(float(Fa[np.argmax(abs(Fa))]), 5)], seconds=round(time.time() - t, 1))
            with open(out, 'a') as f: f.write(json.dumps(rec) + '\n')
            print('n = %d seed %d L = %d: <F> = %+.4f +- %.4f' % (n, seed, L, Fm, Fe), flush=True)

def predictions():
    """(n, seed, L) -> (prediction, error, D<c^2>, F): from `run` where present, otherwise from `scan` + `scanotoc`."""
    pred = {}
    Fs = {(r['n'], r['seed'], r['L']): r for r in jl(SCANF)}
    for path in (SCAN, PROF):
        for r in jl(path):
            n = r['n']
            for L in (2*n, 4*n):
                if L <= r['lmax'] and (n, r['seed'], L) in Fs:
                    f = Fs[(n, r['seed'], L)]; c2 = r['Dc2'][L-1]/2.0**n
                    pred[(n, r['seed'], L)] = (prediction(n, f['F'], c2), float(np.hypot(f['F_err'], r['Dc2_err'][L-1])), r['Dc2'][L-1], f['F'])
    for r in jl(OUT):
        if 'pred' in r: pred[(r['n'], r['seed'], r['L'])] = (r['pred'], r['pred_err'], r['Dc2'], r['F'])
    return pred

def simulations(long=False):
    """(n, seed, L) -> (V(D+1), error) of the standard runs (500 trajectories, max(300, 30 n) measurements), all files of data/."""
    sim = {}
    names = ('ring_haar',) if RING[0] else ('fixed_haar_gatewise', 'fixed_haar_gatewise_small_n', 'more_seeds_haar', 'onestep_tests', 'long_runs')
    for fn in sorted(os.listdir(DATA)):
        if fn.endswith('.jsonl') and fn.split('_2026')[0] in names:
            for r in jl(os.path.join(DATA, fn)):
                std = r['T'] == max(300, 30*r['n'])
                if r.get('nseq') == 500 and r.get('toff') == 1000 and (r['T'] == 3000 if long else std): sim.setdefault((r['n'], r['seed'], r['L']), (r['V_ratio'], r['V_err']))
    return sim

def scantable(path=None):
    rows = jl(path or SCAN)
    if not rows: print('no scan data'); return
    summ = {}; full = {}
    print('one-step excess D<c^2> over scanned circuits (c only). "tail from L" = largest value at any depth >= L up to lmax')
    print('  n  circuits   K   | at L = 2n: median   90%    99%    max   >1%   >3%   | at L = 4n: median   90%    99%    max   >1%   >3%   | tail from 2n: >1%  >3% | tail from 3n: >1%  >3%')
    for n in sorted({r['n'] for r in rows}):
        rr = [r for r in rows if r['n'] == n and r['lmax'] >= 4*n]
        if not rr: continue
        A = np.array([r['Dc2'][:4*n] for r in rr]); a2 = A[:, 2*n-1]; a4 = A[:, 4*n-1]; t2 = A[:, 2*n-1:].max(1); t3 = A[:, 3*n-1:].max(1)
        Fs = {(f['seed'], f['L']): f['F'] for f in jl(SCANF) if f['n'] == n}; wf = [r for r in rr if (r['seed'], 2*n) in Fs and (r['seed'], 4*n) in Fs]
        if wf:
            e2 = np.array([r['Dc2'][2*n-1] + Fs[(r['seed'], 2*n)] for r in wf]); e4 = np.array([r['Dc2'][4*n-1] + Fs[(r['seed'], 4*n)] for r in wf])
            full[n] = dict(circuits=len(wf), L2n=dict(median=float(np.median(e2)), q90=float(np.quantile(e2, .9)), max=float(e2.max()), seed_of_max=int(wf[int(e2.argmax())]['seed']),
                                                     frac_gt_1pct=float(np.mean(e2 > .01)), frac_gt_2pct=float(np.mean(e2 > .02)), frac_gt_3pct=float(np.mean(e2 > .03)), n_gt_2pct=int(np.sum(e2 > .02))),
                           L4n=dict(median=float(np.median(e4)), q90=float(np.quantile(e4, .9)), max=float(e4.max()), seed_of_max=int(wf[int(e4.argmax())]['seed']),
                                    frac_gt_1pct=float(np.mean(e4 > .01)), frac_gt_2pct=float(np.mean(e4 > .02)), frac_gt_3pct=float(np.mean(e4 > .03)), n_gt_2pct=int(np.sum(e4 > .02))))
        q = lambda x: (np.median(x), np.quantile(x, .9), np.quantile(x, .99), x.max(), np.mean(x > .01), np.mean(x > .03))
        print('%3d   %4d   %5d  |           %7.4f %6.4f %6.4f %6.3f  %3.0f%%  %3.0f%%  |           %7.4f %6.4f %6.4f %6.3f  %3.0f%%  %3.0f%%  |             %3.0f%%  %3.0f%% |             %3.0f%%  %3.0f%%'
              % ((n, len(rr), rr[0]['K']) + q(a2)[:4] + (100*q(a2)[4], 100*q(a2)[5]) + q(a4)[:4] + (100*q(a4)[4], 100*q(a4)[5])
                 + (100*np.mean(t2 > .01), 100*np.mean(t2 > .03), 100*np.mean(t3 > .01), 100*np.mean(t3 > .03))))
        summ['n%d' % n] = dict(circuits=len(rr), K=rr[0]['K'], noise=float(np.median([r['Dc2_err'][2*n-1] for r in rr])),
                               L2n=dict(zip(('median', 'q90', 'q99', 'max', 'frac_gt_1pct', 'frac_gt_3pct'), map(float, q(a2)))),
                               L4n=dict(zip(('median', 'q90', 'q99', 'max', 'frac_gt_1pct', 'frac_gt_3pct'), map(float, q(a4)))),
                               tail_from_2n=dict(frac_gt_1pct=float(np.mean(t2 > .01)), frac_gt_3pct=float(np.mean(t2 > .03))),
                               tail_from_3n=dict(frac_gt_1pct=float(np.mean(t3 > .01)), frac_gt_3pct=float(np.mean(t3 > .03))),
                               edge_pair_fraction_among_gt_1pct_at_2n=float(np.mean([r['top_pair'][str(2*n)][0] in (1, n-1) for r in rr if r['Dc2'][2*n-1] > .01])) if np.any(a2 > .01) else None)
    print('circuits with D<c^2> > 1% at L = 2n: position of the largest pair (distance 0: the pair at an end of the chain, a = 1 or n-1) and its share of the sum over pairs')
    for n in sorted({r['n'] for r in rows}):
        sl = [r for r in rows if r['n'] == n and r['lmax'] >= 2*n and r['Dc2'][2*n-1] > .01]
        if not sl: continue
        d = [min(r['top_pair'][str(2*n)][0] - 1, n - 1 - r['top_pair'][str(2*n)][0]) for r in sl]; sh = [r['top_pair'][str(2*n)][1]/(n*r['Dc2'][2*n-1]) for r in sl]
        print('%3d   %3d circuits: distance 0: %d, 1: %d, 2: %d, larger: %d;  median share of the largest pair %.2f' % (n, len(sl), d.count(0), d.count(1), d.count(2), sum(x > 2 for x in d), np.median(sh)))
        summ['n%d' % n]['slow_at_2n'] = dict(circuits=len(sl), end_pair=d.count(0), next_to_end=d.count(1), two_from_end=d.count(2), bulk=int(sum(x > 2 for x in d)), median_share_of_largest_pair=float(np.median(sh)))
    if full:
        print('one-step excess F + D<c^2> (circuits with the OTOC term computed)')
        print('  n  circuits | L = 2n: median   90%     max (seed)   >1%   >2%   >3%  | L = 4n: median   90%     max (seed)   >1%   >2%   >3%')
        for n in sorted(full):
            a, b = full[n]['L2n'], full[n]['L4n']
            print('%3d   %4d   |        %7.4f %7.4f %7.4f (%4d) %4.1f%% %4.1f%% %4.1f%%  |        %7.4f %7.4f %7.4f (%4d) %4.1f%% %4.1f%% %4.1f%%'
                  % (n, full[n]['circuits'], a['median'], a['q90'], a['max'], a['seed_of_max'], 100*a['frac_gt_1pct'], 100*a['frac_gt_2pct'], 100*a['frac_gt_3pct'],
                     b['median'], b['q90'], b['max'], b['seed_of_max'], 100*b['frac_gt_1pct'], 100*b['frac_gt_2pct'], 100*b['frac_gt_3pct']))
            summ['n%d' % n]['with_otoc'] = full[n]
    json.dump(summ, open(os.path.join(DATA, SUMM[1]), 'w'), indent=1)
    print('wrote data/' + SUMM[1])

# ------------------------------------------------------------------ the same end gates in a longer chain
EXT = os.path.join(DATA, 'onestep_extend_haar.jsonl')
def extended_gates(n, seed, n2, side):
    """Circuit on n2 >= n qubits (n2 - n even) that contains haar_gates(n, seed) unchanged at one end: side = 'left' keeps
    them on qubits 0..n-1 and adds new Haar gates to the right; side = 'right' keeps them on the last n qubits. The new
    gates come from default_rng(7*10**6 + 1000*n2 + seed)."""
    gates, n1 = svsim.haar_gates(n, seed); k = n2 - n; assert k >= 0 and k % 2 == 0
    if k == 0: return gates, n1
    r = np.random.default_rng(7*10**6 + 1000*n2 + seed)
    def haar():
        A = r.normal(size=(4, 4)) + 1j*r.normal(size=(4, 4)); q, R = np.linalg.qr(A); return q*(np.diag(R)/abs(np.diag(R)))
    sh = 0 if side == 'left' else k
    l1 = [(i + sh, G) for i, G in gates[:n1]]; l2 = [(i + sh, G) for i, G in gates[n1:]]
    new1 = range(n, n2 - 1, 2) if side == 'left' else range(0, k, 2)
    new2 = range(n - 1, n2 - 1, 2) if side == 'left' else range(1, k, 2)
    l1 += [(i, haar()) for i in new1]; l2 += [(i, haar()) for i in new2]
    out = sorted(l1, key=lambda g: g[0]) + sorted(l2, key=lambda g: g[0]); svsim.check_layers(out, len(l1))
    assert sorted(i for i, _ in out) == list(range(n2 - 1))
    return out, len(l1)

def extend(n, seed, n2max, side, K, workers, out=EXT):
    """D c_a^2 of the end pair (a = 1 after 0 for side 'left', a = n2-1 after n2-2 for 'right') at every depth up to 4 n2."""
    done = {(r['n'], r['seed'], r['n2'], r['side']) for r in jl(out)}
    for n2 in range(n, n2max + 1, 2):
        if (n, seed, n2, side) in done: continue
        t = time.time(); gates, n1 = extended_gates(n, seed, n2, side); D = 2**n2; depths = list(range(1, 4*n2 + 1))
        cc = consecutive_c(n2, gates, depths, K=K, rng=np.random.default_rng(3*10**6 + seed + n2), workers=workers)
        a = 1 if side == 'left' else n2 - 1
        rec = dict(fam='haar_extended', n=n, seed=seed, n2=n2, side=side, K=min(K, D), pair=a,
                   c2_pair=[float(cc[L][3][a]) for L in depths], Dc2=[round(D*cc[L][0], 6) for L in depths], Dc2_err=[round(D*cc[L][1], 6) for L in depths], seconds=round(time.time() - t, 1))
        with open(out, 'a') as f: f.write(json.dumps(rec) + '\n')
        print('n = %d seed %d extended to %d qubits (%s end kept): end pair c^2 at L = 24: %.3e;  D<c^2> at L = 2 n2: %.4f +- %.4f, at 4 n2: %.4f +- %.4f  (%.0f s)'
              % (n, seed, n2, side, rec['c2_pair'][23], rec['Dc2'][2*n2-1], rec['Dc2_err'][2*n2-1], rec['Dc2'][4*n2-1], rec['Dc2_err'][4*n2-1], rec['seconds']), flush=True)

def extendsim(n, seed, n2, side, mult, workers, out):
    """Full simulation (standard settings) of the extended circuit at L = mult * n2."""
    gates, n1 = extended_gates(n, seed, n2, side); L = int(round(mult*n2)); T = max(300, 30*n2); t = time.time()
    psi, u = svsim.e1_stream(n2, seed, 500, T, 1000); P = svsim.run_c(psi, n2, gates, n1, L, u, workers=workers)
    rec = dict(fam='haar_extended', n=n2, base_n=n, side=side, L=L, mode='cyc', seed=seed); rec.update({k: (float(v) if np.isscalar(v) else v) for k, v in svsim.stats(P, n2).items()})
    rec.update(nseq=500, T=T, toff=1000, backend='c', dtype='c128', seconds=round(time.time() - t, 1))
    with open(out, 'a') as f: f.write(json.dumps(rec) + '\n')
    print('extended circuit (n = %d seed %d, %s end kept) on %d qubits, L = %d: V(D+1) = %.4f +- %.4f  (%.0f s)' % (n, seed, side, n2, L, rec['V_ratio'], rec['V_err'], rec['seconds']), flush=True)

def table():
    sim = simulations(); pred = predictions(); keys = sorted(k for k in pred if k in sim)
    if not keys: print('no overlapping circuits'); return
    summ = {}
    print('one-step prediction against the simulation (standard runs); pull = (sim - prediction)/error')
    print('  n    L  circuits  mean sim +- sem   rms(sim - 1)   rms(sim - prediction)   mean stat err   chi2 vs 1   chi2 vs prediction   largest sim (seed): sim, prediction')
    for n, L in sorted({(k[0], k[2]) for k in keys}):
        kk = [k for k in keys if k[0] == n and k[2] == L]
        s = np.array([sim[k][0] for k in kk]); e = np.array([sim[k][1] for k in kk]); p = np.array([pred[k][0] for k in kk]); pe = np.array([pred[k][1] for k in kk])
        j = int(s.argmax()); chi1 = float(np.sum(((s - 1)/e)**2)); chip = float(np.sum((s - p)**2/(e**2 + pe**2)))
        print('%3d  %3d   %3d    %.4f +- %.4f     %.4f          %.4f               %.4f       %8.1f      %8.1f           seed %d: %.4f, %.4f +- %.4f'
              % (n, L, len(kk), s.mean(), s.std(ddof=1)/np.sqrt(len(s)) if len(s) > 1 else 0, np.sqrt(np.mean((s - 1)**2)), np.sqrt(np.mean((s - p)**2)), e.mean(), chi1, chip, kk[j][1], s[j], p[j], pe[j]))
        summ['n%d_L%d' % (n, L)] = dict(circuits=len(kk), rms_sim_minus_1=float(np.sqrt(np.mean((s - 1)**2))), rms_sim_minus_pred=float(np.sqrt(np.mean((s - p)**2))),
                                        stat_err=float(e.mean()), mean_sim=float(s.mean()), sem_sim=float(s.std(ddof=1)/np.sqrt(len(s))) if len(s) > 1 else 0.0, max_sim=float(s.max()), min_sim=float(s.min()), mean_pred=float(p.mean()), chi2_vs_1=chi1, chi2_vs_pred=chip,
                                        per_circuit=[dict(seed=k[1], sim=float(a), sim_err=float(b), pred=pred[k][0], pred_err=pred[k][1], Dc2=pred[k][2], F=pred[k][3]) for k, a, b in zip(kk, s, e)])
    lsim = simulations(long=True); kk = sorted(k for k in pred if k in lsim)
    if kk:
        print('runs of 3000 measurements (statistical error about 0.0014):')
        for n, L in sorted({(k[0], k[2]) for k in kk}):
            k2 = [k for k in kk if k[0] == n and k[2] == L]; s = np.array([lsim[k][0] for k in k2]); e = np.array([lsim[k][1] for k in k2]); p = np.array([pred[k][0] for k in k2]); pe = np.array([pred[k][1] for k in k2])
            print('%3d  %3d   %3d   rms(sim - 1) %.4f   rms(sim - prediction) %.4f   mean(sim - prediction) %+.4f +- %.4f   chi2 vs 1 %.1f, vs prediction %.1f'
                  % (n, L, len(k2), np.sqrt(np.mean((s - 1)**2)), np.sqrt(np.mean((s - p)**2)), np.mean(s - p), np.std(s - p, ddof=1)/np.sqrt(len(k2)) if len(k2) > 1 else float('nan'),
                     np.sum(((s - 1)/e)**2), np.sum((s - p)**2/(e**2 + pe**2))))
            summ['long_n%d_L%d' % (n, L)] = dict(circuits=len(k2), rms_sim_minus_1=float(np.sqrt(np.mean((s - 1)**2))), rms_sim_minus_pred=float(np.sqrt(np.mean((s - p)**2))),
                                                 mean_sim_minus_pred=float(np.mean(s - p)), chi2_vs_1=float(np.sum(((s - 1)/e)**2)), chi2_vs_pred=float(np.sum((s - p)**2/(e**2 + pe**2))))
    json.dump(summ, open(os.path.join(DATA, SUMM[0]), 'w'), indent=1)
    print('wrote data/' + SUMM[0])

def figure():
    """figs/fig_onestep.{pdf,png}: (a) simulated V(D+1) against the one-step prediction, every stored circuit; (b) the same
    near the law; (c) one-step excess against depth for the slowest and a typical circuit at n = 12, with the simulated excess."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    C = {1: '#00b894', 2: '#6a4ce2', 4: '#f47230'}; MK = {1: '^', 2: 'o', 4: 's'}; INK = '#222222'; GREY = '#8a8a8a'
    sim = simulations(); pr = predictions()
    rows = [dict(n=k[0], seed=k[1], L=k[2], pred=pr[k][0]) for k in sorted(pr) if k in sim and k[2] in (k[0], 2*k[0], 4*k[0])]
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.frameon': False, 'pdf.fonttype': 42})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw=dict(wspace=0.36))
    for ax, lim in ((a, (0.97, 2.0)), (b, (0.984, 1.112))):
        ax.plot(lim, lim, color=INK, lw=0.6, zorder=1)
        for mult in (1, 2, 4):
            rr = [r for r in rows if r['L'] == mult*r['n']]
            x = [r['pred'] for r in rr]; y = [sim[(r['n'], r['seed'], r['L'])][0] for r in rr]; e = [sim[(r['n'], r['seed'], r['L'])][1] for r in rr]
            if ax is b: ax.errorbar(x, y, e, fmt=MK[mult], color=C[mult], ms=2.6, lw=0.5, alpha=0.9, zorder=3, label='$L=%sn$' % ('' if mult == 1 else mult))
            else: ax.plot(x, y, MK[mult], color=C[mult], ms=2.8, mew=0, alpha=0.9, zorder=3, label='$L=%sn$' % ('' if mult == 1 else mult))
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel('one-step prediction'); ax.set_ylabel('simulated $V(D+1)$')
    a.set_xscale('log'); a.set_yscale('log'); tk = [1, 1.2, 1.5, 2]
    for axis in (a.xaxis, a.yaxis): axis.set_ticks(tk); axis.set_ticklabels(['%g' % t for t in tk]); axis.set_ticks([], minor=True)
    a.legend(loc='upper left', fontsize=7, handletextpad=0.2, borderaxespad=0.3)
    a.text(-0.24, 1.03, '(a)', transform=a.transAxes, fontsize=9); b.text(-0.27, 1.03, '(b)', transform=b.transAxes, fontsize=9); c.text(-0.25, 1.03, '(c)', transform=c.transAxes, fontsize=9)
    prof = {(r['n'], r['seed']): r for r in jl(PROF)}
    n = 12; picks = [(6, '#6a4ce2', 'slowest of 12'), (3, GREY, 'typical')]; first = True
    for seed, col, lab in picks:
        if (n, seed) not in prof: continue
        y = np.array(prof[(n, seed)]['Dc2']); L = np.arange(1, len(y) + 1)
        c.plot(L/n, np.maximum(y, 1e-5), '-', color=col, lw=0.9, label=lab, zorder=2)
        for Ld in (n, 2*n, 4*n):                                   # simulated excess, where it is resolved (more than two standard errors)
            if (n, seed, Ld) in sim and sim[(n, seed, Ld)][0] - 1 > 2*sim[(n, seed, Ld)][1]:
                v, e = sim[(n, seed, Ld)]
                c.errorbar([Ld/n], [v - 1], [e], fmt='o', mfc='white', color=col, ms=3.6, lw=0.7, capsize=1.5, zorder=4, label='simulation' if first else None); first = False
    c.set_yscale('log'); c.set_ylim(1e-4, 20); c.set_xlim(0, 6); c.set_xlabel('periods between measurements, $L/n$'); c.set_ylabel('$D\\langle c_1^2\\rangle$ and $V(D+1)-1$, $n=12$')
    c.axhline(2.0**-n, color=INK, lw=0.5, ls=':', zorder=1); c.text(0.12, 2.0**-n*1.25, '$1/D$', ha='left', va='bottom', fontsize=6.5, color=INK)
    c.legend(loc='upper right', fontsize=7, handlelength=1.4, borderaxespad=0.4)
    os.makedirs(os.path.join(HERE, 'figs'), exist_ok=True)
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, 'figs', 'fig_onestep.' + ext), bbox_inches='tight', dpi=300)
    print('wrote figs/fig_onestep.pdf, .png (%d circuits)' % len(rows))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('args', nargs='*', type=int)
    ap.add_argument('--mult', default=None); ap.add_argument('--K', type=int, default=None); ap.add_argument('--nvec', type=int, default=4); ap.add_argument('--toff', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=2); ap.add_argument('--out', default=None); ap.add_argument('--lmax', type=int, default=None); ap.add_argument('--nvec0', type=int, default=None); ap.add_argument('--side', default='left'); ap.add_argument('--ring', action='store_true')
    a = ap.parse_args()
    if a.ring: set_ring()
    if a.mode == 'check': sys.exit(0 if check() else 1)
    if a.mode == 'table': table(); return
    if a.mode == 'scantable': scantable(a.out); return
    if a.mode == 'figure': figure(); return
    n, s0, s1 = a.args
    if a.mode == 'run':
        run(n, s0, s1, [float(x) for x in (a.mult or '1,2,4').split(',')], a.K or 4096, a.nvec, a.workers, a.out or OUT)
    elif a.mode == 'ringsim': ringsim(n, s0, s1, float(a.mult or 2), a.workers, a.out or (RINGSIM if a.toff == 1000 else RINGREP), a.toff)
    elif a.mode == 'extend': extend(n, s0, s1, a.side, a.K or 2048, a.workers)
    elif a.mode == 'extendsim': extendsim(n, s0, s1, a.side, float(a.mult or 2), a.workers, a.out or os.path.join(DATA, 'onestep_extend_sim.jsonl'))
    elif a.mode == 'scanotoc': scan_otoc(n, s0, s1, a.nvec0, a.out or SCANF)
    elif a.mode == 'scan':
        scan(n, s0, s1, a.lmax or 4*n, a.K or 1024, a.workers, a.out or SCAN)
    else: raise SystemExit(__doc__)

if __name__ == '__main__': main()
