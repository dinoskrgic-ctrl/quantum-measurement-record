# Hardware package for the measurement-record paper: circuits, exact references and analysis for two experiments.
#   A. Outcome-reversal test: one fixed matchgate circuit on n qubits with T mid-circuit Z measurements, run from every
#      computational-basis initial state (their uniform mixture is the maximally mixed state). Theory: P(s) = P(-s), so every
#      record correlator with an odd number of bits vanishes. No simulation of the circuit is needed to analyse it.
#   B. Predictability benchmark: fresh random matchgates in every circuit, L brickwork periods between measurements, start
#      |0...0>. A Gaussian (free-fermion) verifier computes the model bias x_t before every measurement from the reported
#      record; V_hat = <s_t x_t> is compared with the law 1/(N-1), N = 2n, and with the verifier's own <x_t^2>.
# Conventions. Qubit j carries the Majoranas c_{2j} = Z_0..Z_{j-1} X_j and c_{2j+1} = Z_0..Z_{j-1} Y_j, so i c_{2j} c_{2j+1} = -Z_j.
# A two-qubit gate on (j, j+1) is a 4x4 unitary written in the basis |q_j q_{j+1}> (q_j most significant) and is passed to
# Qiskit as qc.unitary(U, [j+1, j]).  Outcomes are s = +1 for bit 0 (Z = +1) and s = -1 for bit 1.  Classical bit t holds
# the outcome of measurement t.
import itertools, json
import numpy as np
from scipy.linalg import expm, logm
I2 = np.eye(2, dtype=complex); X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex)
LOC = [np.kron(X, I2), np.kron(Y, I2), np.kron(Z, X), np.kron(Z, Y)]          # local Majoranas of a qubit pair
ZZ = np.kron(Z, Z)

# ------------------------------------------------------------------ gates
def matchgate(rng):
    """Haar-random parity-preserving matchgate. Returns (U, R): U is 4x4 unitary, R in SO(4) with U^dag c_i U = sum_j R_ij c_j."""
    while True:
        Q, T = np.linalg.qr(rng.normal(size=(4, 4))); Q = Q*np.sign(np.diag(T))
        if np.linalg.det(Q) < 0: Q[:, 0] *= -1
        A = logm(Q)
        if np.abs(A.imag).max() < 1e-9: break
    A = A.real; A = (A-A.T)/2; G = sum(A[i, j]*LOC[i]@LOC[j] for i in range(4) for j in range(4))/4; U = expm(G)
    R = np.array([[np.trace(LOC[j]@U.conj().T@LOC[i]@U).real/4 for j in range(4)] for i in range(4)])
    assert abs(R@R.T-np.eye(4)).max() < 1e-9
    return U, R
def brickwork(n, periods, rng):
    """list of (j, U, R) for `periods` brickwork periods on an open chain: bonds (0,1),(2,3),... then (1,2),(3,4),..."""
    return [(j,)+matchgate(rng) for _ in range(periods) for off in (0, 1) for j in range(off, n-1, 2)]

# ------------------------------------------------------------------ Qiskit circuits
def build_circuit(n, steps, init_bits=None, phi_zz=0.0, name=None):
    """steps: list over measurements of (gate list, measured qubit). init_bits: tuple of 0/1. phi_zz: extra exp(-i phi Z Z) after each gate."""
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    q = QuantumRegister(n, 'q'); c = ClassicalRegister(len(steps), 'rec'); qc = QuantumCircuit(q, c, name=name)
    for j, b in enumerate(init_bits or ()):
        if b: qc.x(j)
    for t, (gates, site) in enumerate(steps):
        for j, U, R in gates:
            qc.unitary(U, [j+1, j], label='mg')
            if phi_zz: qc.rzz(2*phi_zz, j, j+1)
        qc.barrier(); qc.measure(site, c[t])
    return qc
def records_from_bitstrings(bitstrings, T):
    """Qiskit prints classical bit 0 rightmost. Returns array (shots, T) of s = +1 / -1 in time order."""
    a = np.array([[int(ch) for ch in b[::-1][:T]] for b in bitstrings]); return 1-2*a

# ------------------------------------------------------------------ experiment definitions (deterministic from the seed)
def experiment_A(n=4, T=8, seed=2026, phi_zz=0.0):
    """fixed circuit, one brickwork period between measurements, all 2^n initial bit strings."""
    rng = np.random.default_rng(seed); period = brickwork(n, 1, rng); steps = [(period, t % n) for t in range(T)]
    inits = list(itertools.product([0, 1], repeat=n))
    return dict(n=n, T=T, steps=steps, inits=inits, circuits=[build_circuit(n, steps, b, phi_zz, name='A_'+''.join(map(str, b))) for b in inits])
def experiment_B(n=4, T=12, periods=2, ncirc=200, seed=4052):
    rng = np.random.default_rng(seed); all_steps = [[(brickwork(n, periods, rng), t % n) for t in range(T)] for _ in range(ncirc)]
    return dict(n=n, T=T, periods=periods, all_steps=all_steps, circuits=[build_circuit(n, st, name='B_%03d' % k) for k, st in enumerate(all_steps)])

def experiment_C(n=6, T=24, periods=2, ncirc=10, seed=6063):
    """C. Fixed-dynamics (Floquet) benchmark: for each of ncirc circuits draw ONE brickwork block of `periods` periods of random
    matchgates and repeat that same block before every measurement (cyclic sites), start |0...0>. Same verifier and analysis as B."""
    rng = np.random.default_rng(seed); all_steps = []
    for _ in range(ncirc):
        block = brickwork(n, periods, rng); all_steps.append([(block, t % n) for t in range(T)])
    return dict(n=n, T=T, periods=periods, all_steps=all_steps, circuits=[build_circuit(n, st, name='C_%03d' % k) for k, st in enumerate(all_steps)])

# ------------------------------------------------------------------ exact references (numpy, independent of Qiskit)
def _embed(U, j, n): return np.kron(np.kron(np.eye(2**j), U), np.eye(2**(n-j-2)))
def _zdiag(j, n): return 1-2*((np.arange(2**n) >> (n-1-j)) & 1)
def exact_record_distribution(n, steps, rho0=None, phi_zz=0.0):
    """P(s) for all records, by enumeration with density matrices (n <= 5, T <= 10)."""
    D = 2**n; leaves = {(): np.eye(D)/D if rho0 is None else rho0}
    for gates, site in steps:
        V = np.eye(D, dtype=complex)
        for j, U, R in gates: V = _embed(expm(-1j*phi_zz*ZZ)@U if phi_zz else U, j, n)@V
        z = _zdiag(site, n); new = {}
        for k, rho in leaves.items():
            r = V@rho@V.conj().T
            for s in (1, -1): m = (z == s).astype(float); new[k+(s,)] = r*m[:, None]*m[None, :]
        leaves = new
    return {k: float(np.trace(v).real) for k, v in leaves.items()}

# ------------------------------------------------------------------ Gaussian verifier
def verifier(n, steps, records, init_bits=None):
    """model bias x_t = <Z_site> before each measurement, for every shot. records: (shots, T) array of +-1. Returns (shots, T)."""
    N = 2*n; S, T = records.shape; M = np.zeros((S, N, N)); xs = np.zeros((S, T))
    for j in range(n):
        z0 = 1-2*(init_bits[j] if init_bits is not None else 0); M[:, 2*j, 2*j+1] = -z0; M[:, 2*j+1, 2*j] = z0
    for t, (gates, site) in enumerate(steps):
        Rt = np.eye(N)
        for j, U, R in gates: E = np.eye(N); E[2*j:2*j+4, 2*j:2*j+4] = R; Rt = E@Rt
        M = Rt@M@Rt.T; a, b = 2*site, 2*site+1; xs[:, t] = -M[:, a, b]
        sB = -records[:, t].astype(float); den = (1+sB*M[:, a, b]); bad = np.abs(den) < 1e-9; den = np.where(bad, 1.0, den)
        Ma, Mb = M[:, a, :].copy(), M[:, b, :].copy(); Mn = M + (sB/den)[:, None, None]*(Mb[:, :, None]*Ma[:, None, :]-Ma[:, :, None]*Mb[:, None, :])
        Mn[:, [a, b], :] = 0; Mn[:, :, [a, b]] = 0; Mn[:, a, b] = sB; Mn[:, b, a] = -sB
        M = np.where(bad[:, None, None], M, Mn)          # a reported outcome the model thinks impossible: keep the prior state
    return np.clip(xs, -1, 1)

# ------------------------------------------------------------------ analysis
def analyse_A(records_by_init, nboot=400, seed=1):
    """records_by_init: dict init-bit-tuple -> (shots, T) array. Pools all initial states with equal weight."""
    rng = np.random.default_rng(seed); m = min(len(v) for v in records_by_init.values()); R = np.concatenate([v[:m] for v in records_by_init.values()]); S, T = R.shape
    one = R.mean(0); trip = list(itertools.combinations(range(T), 3)); three = np.array([np.mean(R[:, i]*R[:, j]*R[:, k]) for i, j, k in trip])
    two = np.array([np.mean(R[:, i]*R[:, j]) for i, j in itertools.combinations(range(T), 2)]); se = 1/np.sqrt(S)
    def asym(Rr):
        keys = ((1-Rr)//2)@(1 << np.arange(T)); cnt = np.bincount(keys, minlength=2**T)/len(Rr); return 0.5*np.abs(cnt-cnt[(2**T-1)-np.arange(2**T)]).sum()
    A = asym(R); null = np.array([asym(R*rng.choice([-1, 1], size=(S, 1))) for _ in range(nboot)])       # symmetrised data: sampling floor of A
    out = dict(shots=int(S), T=int(T), se=float(se), max_abs_one_point=float(np.abs(one).max()), one_point=[float(v) for v in one], max_abs_three_point=float(np.abs(three).max()),
               rms_three_point=float(np.sqrt(np.mean(three**2))), max_abs_two_point=float(np.abs(two).max()), chi2_odd=float((np.sum(one**2)+np.sum(three**2))/se**2), dof_odd=int(T+len(trip)),
               asymmetry=float(A), asymmetry_floor=float(null.mean()), asymmetry_floor_sd=float(null.std()))
    z, o = tuple([0]*len(next(iter(records_by_init)))), tuple([1]*len(next(iter(records_by_init))))
    if z in records_by_init and o in records_by_init:
        a, b = records_by_init[z], -records_by_init[o]; key = lambda Rr: np.bincount(((1-Rr)//2)@(1 << np.arange(T)), minlength=2**T)/len(Rr)
        tv = 0.5*np.abs(key(a)-key(b)).sum(); both = np.concatenate([a, b]); fl = []
        for _ in range(nboot): p = rng.permutation(len(both)); fl.append(0.5*np.abs(key(both[p[:len(a)]])-key(both[p[len(a):]])).sum())
        out.update(two_setting_distance=float(tv), two_setting_floor=float(np.mean(fl)), two_setting_floor_sd=float(np.std(fl)))
    return out
def analyse_B(n, all_steps, records_list, nboot=400, seed=1):
    """records_list[k]: (shots, T) array for circuit k."""
    rng = np.random.default_rng(seed); N = 2*n; num, den, ll, cnt = [], [], [], []
    for steps, rec in zip(all_steps, records_list):
        x = verifier(n, steps, rec); q = np.clip((1+rec*x)/2, 1e-6, 1); num.append(np.sum(rec*x)); den.append(np.sum(x**2)); ll.append(np.sum(1+np.log2(q))); cnt.append(rec.size)
    num, den, ll, cnt = map(np.array, (num, den, ll, cnt)); K = len(num)
    stat = lambda idx: (num[idx].sum()/cnt[idx].sum()*(N-1), num[idx].sum()/den[idx].sum(), den[idx].sum()/cnt[idx].sum()*(N-1), ll[idx].sum()/cnt[idx].sum())
    base = stat(np.arange(K)); boot = np.array([stat(rng.integers(0, K, K)) for _ in range(nboot)]).std(0)
    names = ['Vhat_times_Nm1', 'fidelity_Vhat_over_model', 'model_V_times_Nm1', 'Ihat_bits']
    out = {k: float(v) for k, v in zip(names, base)}; out.update({k+'_se': float(v) for k, v in zip(names, boot)}); out.update(circuits=int(K), bits=int(cnt.sum()), law=1/(N-1))
    return out
