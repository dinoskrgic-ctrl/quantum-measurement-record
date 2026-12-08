# Checks of the conventions that connect the Qiskit circuits, the exact numpy reference and the Gaussian verifier.
# Run before any device time is spent:  python hardware/validate.py
import itertools, numpy as np
from qiskit.quantum_info import Statevector, Operator
import record_hw as hw
ok_all = True
def report(name, ok, detail):
    global ok_all; ok_all &= bool(ok); print('PASS' if ok else 'FAIL', '|', name, '|', detail, flush=True)
rng = np.random.default_rng(7); n = 4
# 1. matchgates are parity preserving, odd under Theta (no ZZ content), and compile to two CZ
U, R = hw.matchgate(rng); par = np.kron(hw.Z, hw.Z)
from qiskit import QuantumCircuit, transpile
qc = QuantumCircuit(2); qc.unitary(U, [1, 0]); tq = transpile(qc, basis_gates=['cz', 'rz', 'sx', 'x'], optimization_level=3)
report('matchgate: parity preserving, compiles to 2 CZ', abs(U@par-par@U).max() < 1e-10 and tq.count_ops().get('cz', 0) <= 2, 'CZ count %d, det R = %.3f' % (tq.count_ops().get('cz', 0), np.linalg.det(R)))
# 2. Qiskit circuit = numpy reference (qubit ordering), without measurements
gates = hw.brickwork(n, 2, rng); V = np.eye(2**n, dtype=complex)
for j, Ug, Rg in gates: V = hw._embed(Ug, j, n)@V
qc = QuantumCircuit(n); qc.x(1)
for j, Ug, Rg in gates: qc.unitary(Ug, [j+1, j])
psi_np = V@np.eye(2**n)[:, int('0100', 2)]; sv = Statevector(qc)
zq = [sv.expectation_value(Operator.from_label('I'*(n-1-j)+'Z'+'I'*j)).real for j in range(n)]; zn = [float(np.sum(abs(psi_np)**2*hw._zdiag(j, n))) for j in range(n)]
report('Qiskit circuit vs numpy reference, <Z_j>', np.allclose(zq, zn, atol=1e-10), 'max difference %.1e' % np.abs(np.array(zq)-zn).max())
# 3. Gaussian verifier vs exact conditional probabilities along every record of a short run
steps = [(hw.brickwork(n, 1, rng), t % n) for t in range(6)]; init = (0, 1, 0, 0); rho0 = np.zeros((2**n, 2**n)); k = int(''.join(map(str, init)), 2); rho0[k, k] = 1
P = hw.exact_record_distribution(n, steps, rho0); recs = np.array(list(P)); xs = hw.verifier(n, steps, recs, init); err = 0
for r, x in zip(recs, xs):
    p = 1.0
    for t in range(len(steps)): p *= (1+r[t]*x[t])/2
    err = max(err, abs(p-P[tuple(r)]))
report('Gaussian verifier vs exact record probabilities (all 64 records)', err < 1e-10, 'max |P_verifier - P_exact| = %.1e' % err)
# 4. symmetry of the experiment-A circuit, exact, and its breaking by ZZ
ex = hw.experiment_A(); P = hw.exact_record_distribution(ex['n'], ex['steps']); a = 0.5*sum(abs(P[s]-P[tuple(-x for x in s)]) for s in P)
Pz = hw.exact_record_distribution(ex['n'], ex['steps'], phi_zz=0.05); az = 0.5*sum(abs(Pz[s]-Pz[tuple(-x for x in s)]) for s in Pz)
c3 = max(abs(sum(p*s[i]*s[j]*s[k] for s, p in Pz.items())) for i, j, k in itertools.combinations(range(8), 3))
report('experiment A circuit: exact symmetry; broken by a ZZ angle of 0.05', a < 1e-12 and az > 0.02, 'A = %.1e ideal, %.3f with ZZ (largest three-point correlator %.3f)' % (a, az, c3))
# 5. bit order of sampled records: Aer samples of circuit A against the exact distribution
from qiskit_aer import AerSimulator
sim = AerSimulator(); c = ex['circuits'][5]; res = sim.run(transpile(c, sim), shots=40000, memory=True).result(); rec = hw.records_from_bitstrings(res.get_memory(), ex['T'])
k = int(''.join(map(str, ex['inits'][5])), 2); rho0 = np.zeros((16, 16)); rho0[k, k] = 1; Pe = hw.exact_record_distribution(4, ex['steps'], rho0)
emp = {}
for r in map(tuple, rec): emp[r] = emp.get(r, 0)+1/len(rec)
tv = 0.5*sum(abs(emp.get(s, 0)-p) for s, p in Pe.items()); report('sampled records vs exact distribution (bit order)', tv < 0.06, 'total-variation distance %.3f with 40000 shots (sampling floor about 0.03)' % tv)
print('ALL PASS' if ok_all else 'SOME CHECKS FAILED')
