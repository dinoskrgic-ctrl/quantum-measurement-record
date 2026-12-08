# Selection rule on a 4-qubit device with noise (exact density-matrix enumeration of all 2^T records).
# A = (1/2) sum_s |P(s) - P(-s)|  (total-variation distance between the record distribution and its globally flipped image).
# Claims tested: (i) A = 0 for matchgate circuits from the maximally mixed start (= uniformly random bit-string start);
# (ii) Pauli noise and symmetric readout error keep A = 0 (they commute with Theta); amplitude damping and asymmetric readout do not;
# (iii) two-setting form without a mixed start: P_{|0000>}(s) = P_{|1111>}(-s);  (iv) odd-order record correlators vanish, even ones do not.
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g1_circuits import paulis, gate
n = 4; D = 2**n; chi, Zs = paulis(n)
I2 = np.eye(2); X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex)
def kron_at(ops):   # ops: dict site -> 2x2
    out = np.array([[1]], complex)
    for i in range(n): out = np.kron(out, ops.get(i, I2))
    return out
def circuit(fam, seed):
    r = np.random.default_rng(seed); layers = []
    for off in (0, 1):
        layers.append([(i, gate(fam, chi, [i, i+1], r, n)) for i in range(off, n-1, 2)])
    return layers
def depol2(rho, i, p):
    # uniformly random non-identity Pauli on qubits (i, i+1) with probability p:  (1 - lam) rho + lam Tr_pair(rho) x 1/4,  lam = 16 p/15
    if p == 0: return rho
    lam = 16*p/15; a, r = 2**i, 2**(n-i-2)
    red = np.einsum('iajkal->ijkl', rho.reshape(a, 4, r, a, 4, r)); mix = np.einsum('ijkl,ab->iajkbl', red, np.eye(4)/4).reshape(D, D)
    return (1-lam)*rho + lam*mix
def ampdamp(rho, g):
    if g == 0: return rho
    K0 = np.diag([1, np.sqrt(1-g)]).astype(complex); K1 = np.array([[0, np.sqrt(g)], [0, 0]], complex)
    for i in range(n):
        A0 = kron_at({i: K0}); A1 = kron_at({i: K1}); rho = A0@rho@A0.conj().T + A1@rho@A1.conj().T
    return rho
def zz(i, phi):   # coherent ZZ crosstalk exp(-i phi Z_i Z_{i+1}) (a q = 4, Theta-even generator)
    d = np.real(np.diag(kron_at({i: Z, i+1: Z}))); return np.diag(np.exp(-1j*phi*d))
def step(rho, layers, p2, g, phi=0.0):
    for layer in layers:
        for i, U in layer:
            if phi: U = zz(i, phi)@U
            rho = depol2(U@rho@U.conj().T, i, p2)
        rho = ampdamp(rho, g)
    return rho
def record_probs(layers, rho0, T=8, p2=0.0, g=0.0, e01=0.0, e10=0.0, phi=0.0):
    """exact P(s) over all 2^T records; readout error: true +1 reported as -1 w.p. e01, true -1 reported as +1 w.p. e10."""
    Pj = [[(np.eye(D)+s*Zs[a])/2 for s in (1, -1)] for a in range(n)]; leaves = {(): rho0}
    for t in range(T):
        new = {}
        for key, rho in leaves.items():
            rr = step(rho, layers, p2, g, phi)
            for si, s in enumerate((1, -1)): Pm = Pj[t % n][si]; new[key+(s,)] = Pm@rr@Pm
        leaves = new
    P = {k: np.real(np.trace(v)) for k, v in leaves.items()}
    if e01 or e10:
        Q = {}
        for obs in P:
            tot = 0.0
            for tru, pt in P.items():
                w = pt
                for o, tr in zip(obs, tru): w *= ((1-e01) if o == 1 else e01) if tr == 1 else ((1-e10) if o == -1 else e10)
                tot += w
            Q[obs] = tot
        P = Q
    return P
flip = lambda s: tuple(-x for x in s)
def asym(P, P2=None): P2 = P2 or P; return 0.5*sum(abs(P[s]-P2[flip(s)]) for s in P)
def corr(P, idx): return sum(p*np.prod([s[i] for i in idx]) for s, p in P.items())
if __name__ == '__main__':
    QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'      # quick: one circuit per family
    mixed = np.eye(D)/D; z0 = np.zeros((D, D), complex); z0[0, 0] = 1; z1 = np.zeros((D, D), complex); z1[-1, -1] = 1
    print('# family seed | A ideal | A depol p2=1% | A sym readout 2% | A amp-damp 1%,3% per layer | A asym readout (1%,3%) | two-setting |0000> vs |1111>')
    for fam in ['match', 'ferm4', 'haar']:
        for seed in ((1,) if QUICK else (1, 2, 3)):
            L = circuit(fam, seed); P = record_probs(L, mixed)
            row = [asym(P), asym(record_probs(L, mixed, p2=0.01)), asym(record_probs(L, mixed, e01=0.02, e10=0.02)),
                   asym(record_probs(L, mixed, g=0.01)), asym(record_probs(L, mixed, g=0.03)), asym(record_probs(L, mixed, e01=0.01, e10=0.03)),
                   asym(record_probs(L, z0), record_probs(L, z1))]
            print(fam, seed, ' '.join('%.2e' % v for v in row), flush=True)
            if seed == 1:
                c2 = max(abs(corr(P, ij)) for ij in itertools.combinations(range(8), 2)); c3 = max(abs(corr(P, ij)) for ij in itertools.combinations(range(8), 3))
                c4 = max(abs(corr(P, ij)) for ij in itertools.combinations(range(8), 4)); c5 = max(abs(corr(P, ij)) for ij in itertools.combinations(range(8), 5))
                print('   max |k-point record correlator|, k = 2,3,4,5: %.2e %.2e %.2e %.2e' % (c2, c3, c4, c5), flush=True)
    print('# matchgate seed 1: A versus amplitude-damping probability per layer (linear response)')
    L = circuit('match', 1)
    for g in [0.001, 0.003, 0.01, 0.03]: print('  gamma = %.3f  A = %.3e  A/gamma = %.2f' % (g, asym(record_probs(L, mixed, g=g)), asym(record_probs(L, mixed, g=g))/g), flush=True)
    print('# matchgate seed 1: coherent errors. ZZ crosstalk angle phi after every gate (Theta-even) versus a second, different matchgate circuit (Theta-odd miscalibration)')
    for phi in [0.01, 0.02, 0.05, 0.1]: print('  phi = %.2f  A = %.3e  A/phi = %.2f' % (phi, asym(record_probs(L, mixed, phi=phi)), asym(record_probs(L, mixed, phi=phi))/phi), flush=True)
    print('  miscalibrated matchgates (other seed): A = %.2e' % asym(record_probs(circuit('match', 7), mixed)))
    print('# matchgate seed 1: odd correlators induced by errors (max over index sets)')
    for name, kw in [('amp-damp 1%', dict(g=0.01)), ('ZZ phi=0.05', dict(phi=0.05)), ('asym readout 1%,3%', dict(e01=0.01, e10=0.03))]:
        P = record_probs(L, mixed, **kw)
        c1 = max(abs(corr(P, (i,))) for i in range(8)); c3 = max(abs(corr(P, ij)) for ij in itertools.combinations(range(8), 3))
        print('  %-20s max|<s>| = %.2e   max|<sss>| = %.2e' % (name, c1, c3), flush=True)
