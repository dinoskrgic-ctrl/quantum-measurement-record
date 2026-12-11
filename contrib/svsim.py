"""Gate-by-gate state-vector simulator for fixed brickwork circuits with mid-circuit Z measurements.

It replaces the dense 2^n x 2^n unitary of v6/code/e1_floquet.py by the two-qubit gates of one brickwork period,
applied L times between measurements, and otherwise reproduces that script exactly:

  * the circuit of seed s is the one of code/prxq/g1_circuits.floquet('haar', n, s) (same random draws, same order);
  * the trajectories use the random stream of e1_floquet.run (generator seeded with TOFF + s; first the real and
    imaginary parts of the initial states, then one uniform number per trajectory and measurement).

At sizes where e1_floquet.py runs, the two programs therefore follow the same trajectories and give the same
V(D+1) to about ten digits (contrib/validate.py). Two back ends compute the same thing:

  * 'c'     : contrib/sv_kernel.c, compiled on first use with the system C compiler; one call per trajectory,
              trajectories distributed over threads;
  * 'numpy' : pure numpy reference (reshape on the qubit axes + matmul on the whole trajectory batch); slow, used
              for validation and as a fallback when no C compiler is present.
"""
import ctypes, os, subprocess, sys, time, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import digamma

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ circuits
def haar_gates(n, seed):
    """Two-qubit gates of one period of floquet('haar', n, seed), without building any 2^n matrix.
    Returns (gates, n1): gates = [(i, G)] in circuit order, G acting on qubits (i, i+1); the first n1 gates are
    the first layer (i = 0, 2, ...), the others the second layer (i = 1, 3, ...)."""
    r = np.random.default_rng(seed); gates = []; n1 = 0
    for off in range(2):
        for i in range(off, n-1, 2):
            A = r.normal(size=(4, 4)) + 1j*r.normal(size=(4, 4)); q, R = np.linalg.qr(A); q = q*(np.diag(R)/abs(np.diag(R)))
            gates.append((i, q))
        if off == 0: n1 = len(gates)
    return gates, n1

def check_layers(gates, n1):
    for layer in (gates[:n1], gates[n1:]):
        used = [q for i, _ in layer for q in (i, i+1)]
        if len(used) != len(set(used)): raise ValueError('gates within a layer must act on disjoint qubits')

# ------------------------------------------------------------------ random stream of e1_floquet.run
def e1_stream(n, seed, nseq, T, toff=1000):
    """Initial states (nseq, 2^n) complex128 and uniforms (T, nseq), drawn in the order of e1_floquet.run."""
    D = 2**n; r = np.random.default_rng(toff + seed)
    psi = np.empty((nseq, D), complex)
    psi.real = r.normal(size=(nseq, D)); psi.imag = r.normal(size=(nseq, D))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    u = r.random((T, nseq))        # row t is the t-th call r.random(nseq) of e1_floquet.run
    return psi, u

# ------------------------------------------------------------------ numpy reference back end
def apply_gate_np(psi, n, i, G):
    """psi: (B, 2^n). Gate G (4x4) on qubits (i, i+1), qubit 0 = most significant bit."""
    B = psi.shape[0]; R = 2**(n-i-2)
    if R >= 8: return np.matmul(G, psi.reshape(B << i, 4, R)).reshape(B, -1)
    return (psi.reshape(-1, 4*R)@np.kron(G, np.eye(R)).T).reshape(B, -1)

def run_numpy(psi, n, gates, L, u, site=-1, dtype=complex):
    """All trajectories at once. psi (nseq, 2^n) is not modified. Returns p (nseq, T), final psi."""
    psi = psi.astype(dtype); gl = [(i, G.astype(dtype)) for i, G in gates]; T, nseq = u.shape; P = np.empty((nseq, T))
    for t in range(T):
        for _ in range(L):
            for i, G in gl: psi = apply_gate_np(psi, n, i, G)
        a = t % n if site < 0 else site
        v = psi.reshape(nseq, 2**a, 2, -1); w = np.sum(v.real.astype(float)**2 + v.imag.astype(float)**2, axis=(1, 3))
        p = w[:, 0]/(w[:, 0] + w[:, 1]); P[:, t] = p
        keep = np.where(u[t] < p.clip(1e-13, 1-1e-13), 0, 1)
        v = v.copy(); v[np.arange(nseq), :, 1-keep, :] = 0; v *= (1/np.sqrt(w[np.arange(nseq), keep]))[:, None, None, None].astype(v.real.dtype)
        psi = v.reshape(nseq, -1)
    return P, psi

# ------------------------------------------------------------------ C back end
_LIB = {}
def _build(real):
    src = os.path.join(HERE, 'sv_kernel.c'); tag = hashlib.sha1(open(src, 'rb').read()).hexdigest()[:10]
    bdir = os.path.join(HERE, 'build'); os.makedirs(bdir, exist_ok=True)
    out = os.path.join(bdir, 'sv_kernel_%s_%s.so' % ('f64' if real == 'double' else 'f32', tag))
    if not os.path.exists(out):
        cc = os.environ.get('CC', 'cc'); name = 'run_traj_f64' if real == 'double' else 'run_traj_f32'
        base = [cc, '-O3', '-ffp-contract=fast', '-fno-math-errno', '-shared', '-fPIC', '-DREAL=' + real, '-DFNAME=' + name, src, '-o', out + '.tmp', '-lm']
        for extra in (['-mcpu=native'], ['-march=native'], []):
            if subprocess.run(base[:1] + extra + base[1:], capture_output=True).returncode == 0: break
        else: raise RuntimeError('could not compile sv_kernel.c with %s' % cc)
        os.replace(out + '.tmp', out)
    return out

def c_kernel(dtype='c128'):
    """ctypes handle of run_traj for working precision 'c128' or 'c64' (the state passed in and out is always complex128)."""
    if dtype not in _LIB:
        real = {'c128': 'double', 'c64': 'float'}[dtype]; lib = ctypes.CDLL(_build(real))
        f = getattr(lib, 'run_traj_f64' if real == 'double' else 'run_traj_f32')
        dp = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS'); ip = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS'); ci = ctypes.c_int
        f.argtypes = [dp, ci, dp, ip, ci, ci, ci, ci, ci, ci, dp, dp, ci]; f.restype = ci
        _LIB[dtype] = f
    return _LIB[dtype]

def have_c():
    try: c_kernel('c128'); return True
    except Exception: return False

def default_kb(n, dtype='c128'):
    """Cache blocking: keep blocks of at most 2^16 amplitudes (1 MB in double precision)."""
    return max(0, n - (16 if dtype == 'c128' else 17))

def run_c(psi, n, gates, n1, L, u, site=-1, dtype='c128', workers=None, kb=None, progress=None):
    """psi (nseq, 2^n) complex128, C-contiguous, is overwritten by the final states. Returns p (nseq, T)."""
    check_layers(gates, n1); f = c_kernel(dtype); T, nseq = u.shape
    assert psi.dtype == np.complex128 and psi.flags.c_contiguous and psi.shape == (nseq, 2**n)
    garr = np.ascontiguousarray(np.stack([G for _, G in gates]).astype(complex)).view(np.float64).reshape(-1)
    gq = np.array([i for i, _ in gates], np.int32); ut = np.ascontiguousarray(u.T); P = np.empty((nseq, T))
    kb = default_kb(n, dtype) if kb is None else kb; flat = psi.view(np.float64)
    done = [0]; t0 = time.time()
    def one(j):
        rc = f(flat[j], n, garr, gq, len(gates), n1, L, T, 0, site, ut[j], P[j], kb)
        if rc: raise MemoryError('sv_kernel: allocation failed')
        done[0] += 1
        if progress and done[0] % progress == 0: print('#   %d/%d trajectories, %.0f s' % (done[0], nseq, time.time()-t0), file=sys.stderr, flush=True)
    workers = workers or os.cpu_count()
    if workers == 1:
        for j in range(nseq): one(j)
    else:
        with ThreadPoolExecutor(workers) as ex: list(ex.map(one, range(nseq)))
    return P

# ------------------------------------------------------------------ statistics
def Iexact(m): return 1 - (digamma(m+1) - digamma(m/2+1))/np.log(2)

def stats(P, n, m=None):
    """Record statistics from the probabilities P (nseq, T) of outcome +1, as in e1_floquet.run (statistics from
    t >= T//3), plus statistical errors from the scatter between trajectories and the stability in time."""
    nseq, T = P.shape; m = 2.0**n if m is None else m
    p = P.clip(1e-13, 1-1e-13); x = 2*p - 1; x2 = x**2; x4 = x**4; ib = 1 + p*np.log2(p) + (1-p)*np.log2(1-p)
    w = slice(T//3, T); nt = T - T//3
    V = x2[:, w].mean(); X4 = x4[:, w].mean(); I = ib[:, w].mean()      # equal weights: same as the mean of per-step means
    s2 = x2[:, w].mean(1); s4 = x4[:, w].mean(1)                           # per trajectory
    V_err = s2.std(ddof=1)/np.sqrt(nseq)
    S2, S4 = s2.sum(), s4.sum(); jk = ((S4 - s4)/(nseq-1))/((S2 - s2)/(nseq-1))**2   # jackknife over trajectories
    m4 = X4/V**2; m4_err = np.sqrt((nseq-1)/nseq*np.sum((jk - jk.mean())**2))
    thirds = [slice(0, T//3), slice(T//3, T//3 + nt//2), slice(T//3 + nt//2, T)]
    vt = [x2[:, s].mean()*(m+1) for s in thirds]; vte = [x2[:, s].mean(1).std(ddof=1)/np.sqrt(nseq)*(m+1) for s in thirds]
    nb = T//n; sweeps = (x2[:, :nb*n].reshape(nseq, nb, n).mean((0, 2))*(m+1)) if nb else np.array([])   # one value per sweep over the chain
    return dict(V_ratio=V*(m+1), I_ratio=I/Iexact(m), m4=m4, m4_beta=3*(m+1)/(m+3),
                V_err=V_err*(m+1), m4_err=m4_err, V_first_third=vt[0], V_mid_third=vt[1], V_last_third=vt[2],
                V_thirds_err=[float(e) for e in vte], V_sweeps=[round(float(v), 5) for v in sweeps])

# ------------------------------------------------------------------ one circuit
def simulate(n, L, seed, nseq=500, T=None, toff=1000, backend='auto', dtype='c128', workers=None, kb=None, site=-1, progress=None, return_p=False):
    """One fixed Haar brickwork circuit (seed), L periods between measurements. Returns the statistics dict."""
    T = T or max(300, 30*n); gates, n1 = haar_gates(n, seed); t0 = time.time()
    psi, u = e1_stream(n, seed, nseq, T, toff)
    if backend == 'auto': backend = 'c' if have_c() else 'numpy'
    if backend == 'c': P = run_c(psi, n, gates, n1, L, u, site=site, dtype=dtype, workers=workers, kb=kb, progress=progress)
    else: P, _ = run_numpy(psi, n, gates, L, u, site=site, dtype=complex if dtype == 'c128' else np.complex64)
    out = dict(fam='haar', n=n, L=L, mode='cyc' if site < 0 else 'one', seed=seed); out.update({k: (float(v) if np.isscalar(v) else v) for k, v in stats(P, n).items()})
    out.update(nseq=nseq, T=T, toff=toff, backend=backend, dtype=dtype, seconds=round(time.time()-t0, 1))
    return (out, P) if return_p else out
