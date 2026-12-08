# Per-visit record fidelity for every experiment-C job on ibm_kingston. Usage: python -I v6/code/hw_C_visits.py <repo root>
import sys, json, glob, os, numpy as np
sys.path.insert(0, os.path.join(sys.argv[1], 'hardware'))
import record_hw as hw
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], 'hardware/results/C_ibm_kingston_*[0-9].json'))):
    d = json.load(open(f)); m = d['meta']; n, T = m['n'], m['T']; N = 2*n
    rng = np.random.default_rng(m['seed']); steps_all = []
    for _ in range(m['ncirc']):
        block = hw.brickwork(n, m['periods'], rng); steps_all.append([(block, t % n) for t in range(T)])
    num = np.zeros(T); den = np.zeros(T); cnt = np.zeros(T); per_c = []
    for steps, bits in zip(steps_all, d['data']):
        rec = hw.records_from_bitstrings(bits, T); x = hw.verifier(n, steps, rec)
        num += (rec*x).sum(0); den += (x**2).sum(0); cnt += rec.shape[0]
        per_c.append(((rec*x).sum(0), (x**2).sum(0)))
    nv = T//n; vis = []
    for v in range(nv):
        sl = slice(v*n, (v+1)*n)
        F = num[sl].sum()/den[sl].sum(); Vm = den[sl].sum()/cnt[sl].sum()*(N-1)
        Fc = [a[sl].sum()/b[sl].sum() for a, b in per_c]; boot = np.random.default_rng(1)
        se = np.std([np.sum([per_c[i][0][sl].sum() for i in idx])/np.sum([per_c[i][1][sl].sum() for i in idx]) for idx in boot.integers(0, len(per_c), (400, len(per_c)))])
        vis.append(dict(visit=v+1, fid=F, fid_se=se, modelV=Vm))
    Ftot = num.sum()/den.sum(); z = num.sum()/np.sqrt(den.sum())
    rows.append(dict(file=os.path.basename(f), job=m.get('job_id'), n=n, T=T, shots=m['shots'], ncirc=m['ncirc'], cz=m['two_qubit_gates_per_circuit'].get('cz'), fid=Ftot, z=z, visits=vis))
    print(json.dumps(rows[-1]))
json.dump(rows, open(os.path.join(sys.argv[1], 'v6/data/hw_C_visits.json'), 'w'), indent=1)
