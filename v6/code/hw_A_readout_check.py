# Direct readout check of experiment A (one job on ibm_kingston: single readout of each qubit, the measurement sequence
# without gates, and experiment A itself), computed from the raw counts independently of contrib/hw_readout_check.py.
# Usage: python -I v6/code/hw_A_readout_check.py <repo root>
import sys, os, json, glob, numpy as np
root = sys.argv[1]; f = sorted(glob.glob(os.path.join(root, 'contrib/data/hw/readout_ibm_kingston_*[0-9].json')))[-1]
d = json.load(open(f)); m = d['meta']; lay = m['layout']; T = m['T']; n = len(lay)
bits = lambda b: [int(c) for c in b[::-1]]          # Qiskit prints classical bit 0 rightmost
single = {}
for c, cnt in zip(m['circuits'], d['data']):
    if c['kind'] == 'single':
        N = sum(cnt.values()); k1 = sum(v for b, v in cnt.items() if bits(b)[0] == 1)
        single[(lay[c['q']], c['b'])] = (k1/N if c['b'] == 0 else 1-k1/N, N)      # P(1|0) or P(0|1)
ro = {}
for q in lay:
    (p10, N0), (p01, N1) = single[(q, 0)], single[(q, 1)]
    ro[q] = (p01-p10, np.sqrt(p01*(1-p01)/N1 + p10*(1-p10)/N0), p01, p10)
wrong = np.zeros((T, 2)); tot = np.zeros((T, 2)); s1 = np.zeros(T); NA = 0
for c, cnt in zip(m['circuits'], d['data']):
    for b, v in cnt.items():
        r = bits(b)[:T]
        if c['kind'] == 'protocol':
            for t in range(T): x = c['bits'][t % n]; tot[t, x] += v; wrong[t, x] += v*(r[t] != x)
        elif c['kind'] == 'A':
            s1 += v*(1-2*np.array(r)); NA += v
p01p = wrong[:, 1]/tot[:, 1]; p10p = wrong[:, 0]/tot[:, 0]; prot = p01p-p10p
A1 = s1/NA; seA = 1/np.sqrt(NA)
pred = np.array([ro[lay[t % n]][0] for t in range(T)]); pse = np.array([ro[lay[t % n]][1] for t in range(T)])
z = (A1-pred)/np.sqrt(seA**2+pse**2); not74 = [t for t in range(T) if lay[t % n] != 74]; is74 = [t for t in range(T) if lay[t % n] == 74]
exc = A1[is74].mean()-ro[74][0]; exc_se = np.sqrt(seA**2/len(is74) + ro[74][1]**2)
out = dict(file=os.path.basename(f), job=m.get('job_id'), date=m.get('date'), layout=lay, A_shots=int(NA),
           readout={q: dict(asym=ro[q][0], se=ro[q][1], p01=ro[q][2], p10=ro[q][3]) for q in lay},
           protocol=[dict(t=t+1, q=lay[t % n], p01=p01p[t], p10=p10p[t], asym=prot[t]) for t in range(T)],
           A_one=A1.tolist(), A_se=seA, z_vs_readout=z.tolist(), chi2_not74=float(np.sum(z[not74]**2)), dof_not74=len(not74),
           chi2_all=float(np.sum(z**2)), q74_excess=exc, q74_excess_se=exc_se)
json.dump(out, open(os.path.join(root, 'v6/data/hw_A_readout_check.json'), 'w'), indent=1)
print('job', out['job'], 'layout', lay, 'A records', NA)
for q in lay: print('  readout q%d: P(0|1) %.4f P(1|0) %.4f asym %+.4f +- %.4f' % (q, ro[q][2], ro[q][3], ro[q][0], ro[q][1]))
for t in range(T): print('  t=%d q%d: protocol asym %+.4f | A <s> %+.4f +- %.4f | readout %+.4f | z %+.1f' % (t+1, lay[t % n], prot[t], A1[t], seA, pred[t], z[t]))
print('  chi2 (qubits 55, 59, 75) %.1f for %d; all %.1f for %d; q74 excess %.4f +- %.4f' % (out['chi2_not74'], len(not74), out['chi2_all'], T, exc, exc_se))
