# Experiment A against IBM's calibration: one-point correlators predicted by the calibrated readout errors of the four
# qubits (no free parameter), against the record and the one-parameter fit on qubit 74 (Sec. VI A, App. G).
# Usage: python -I v6/code/hw_A_calibration.py <repo root>
import sys, os, json, itertools, numpy as np
root = sys.argv[1]; sys.path.insert(0, os.path.join(root, 'hardware')); import record_hw as hw
d = json.load(open(os.path.join(root, 'v6/data/hw_A_corr.json')))
cj = json.load(open(os.path.join(root, 'hardware/calibration/calibration_kingston_2026-12-07.json')))
rng = np.random.default_rng(2026); period = hw.brickwork(4, 1, rng); steps = [(period, t % 4) for t in range(8)]
P0 = hw.exact_record_distribution(4, steps); keys = np.array(list(P0.keys())); p = np.array(list(P0.values()))
trip = list(itertools.combinations(range(8), 3))
def corr_after(conf):  # conf[t] = (p01, p10): s = -1 (bit 1) reported +1 w.p. p01; s = +1 reported -1 w.p. p10
    a = np.array([c[0]-c[1] for c in conf]); b = np.array([1-c[0]-c[1] for c in conf]); m = a[None, :] + b[None, :]*keys
    return p @ m, np.array([p @ (m[:, i]*m[:, j]*m[:, k]) for i, j, k in trip])
def cal(block):
    return {int(q): (v['prob_meas0_prep1']['value'], v['prob_meas1_prep0']['value']) for q, v in block['qubits'].items()}
cals = {'at the runs': cal(cj['jobs']['dcbiodg6hquc73a95nn0']), 'current (10 Dec)': cal(cj['current'])}
out = {}
for tag in ('rerun', 'main'):
    obs1 = np.array(d[tag]['one']); obs3 = np.array(d[tag]['three']); N = d[tag]['shots']; se = 1/np.sqrt(N); lay = d[tag]['layout']
    chi = lambda conf: tuple(float(np.sum((o-x)**2)/se**2) for o, x in zip((obs1, obs3), corr_after(conf)))
    r = dict(shots=N, layout=lay, chi2_null=chi([(0, 0)]*8))
    for name, c in cals.items():
        r['chi2_calibration_' + name] = chi([c[lay[t % 4]] for t in range(8)])
        r['calibrated_asym_' + name] = {q: c[q][0]-c[q][1] for q in lay}
    r['record_asym'] = {lay[q]: float(obs1[[q, q+4]].mean()) for q in range(4)}; r['record_asym_se'] = float(se/np.sqrt(2))
    # binomial error of the calibrated asymmetry, 4096 shots per prepared state (values are multiples of 1/4096)
    c = cals['at the runs']; r['calibrated_asym_se'] = {q: float(np.sqrt(c[q][0]*(1-c[q][0]) + c[q][1]*(1-c[q][1]))/64) for q in lay}
    out[tag] = r
    print(tag, json.dumps(r, indent=1))
json.dump(out, open(os.path.join(root, 'v6/data/hw_A_calibration.json'), 'w'), indent=1)
