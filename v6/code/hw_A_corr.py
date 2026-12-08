# Experiment A on ibm_kingston: one- and three-point record correlators, and the parameter-free ZZ prediction.
# Usage: python -I v6/code/hw_A_corr.py <repo root> v6/data/hw_A_corr.json
import sys, os, json, itertools, numpy as np
sys.path.insert(0, os.path.join(sys.argv[1], 'hardware')); import record_hw as hw
R = os.path.join(sys.argv[1], 'hardware/results')
def records(f):
    d = json.load(open(os.path.join(R, f))); m = d['meta']; T = m['T']; out = []
    for counts in d['data']:
        bits = [b for b, c in counts.items() for _ in range(c)]; out.append(hw.records_from_bitstrings(bits, T))
    k = min(len(r) for r in out); return m, np.concatenate([r[:k] for r in out])
def corr(Rr, T):
    one = Rr.mean(0); trip = list(itertools.combinations(range(T), 3))
    return one, np.array([np.mean(Rr[:, i]*Rr[:, j]*Rr[:, k]) for i, j, k in trip]), trip
def exact_corr(P, T):
    keys = np.array(list(P.keys())); p = np.array(list(P.values())); trip = list(itertools.combinations(range(T), 3))
    return np.array([np.sum(p*keys[:, t]) for t in range(T)]), np.array([np.sum(p*keys[:, i]*keys[:, j]*keys[:, k]) for i, j, k in trip])
res = {}
for tag, f in [('main', 'A_ibm_kingston_20261207_164544.json'), ('zz', 'A_ibm_kingston_20261207_164618_phi0.05.json'), ('rerun', 'A_ibm_kingston_20261207_165917.json')]:
    m, Rr = records(f); T = m['T']; one, three, trip = corr(Rr, T)
    res[tag] = dict(shots=len(Rr), one=one.tolist(), three=three.tolist(), layout=m['layout'], job=m.get('job_id'), cz=m['two_qubit_gates_per_circuit'])
ex = hw.experiment_A.__wrapped__ if hasattr(hw.experiment_A, '__wrapped__') else None
rng = np.random.default_rng(2026); period = hw.brickwork(4, 1, rng); steps = [(period, t % 4) for t in range(8)]
for phi in (0.0, 0.05):
    o, t3 = exact_corr(hw.exact_record_distribution(4, steps, phi_zz=phi), 8); res['ideal_%g' % phi] = dict(one=o.tolist(), three=t3.tolist())
# readout model: qubit 4 of the line (measurements t = 3, 7) reports +1 for a true -1 with probability e
P0 = hw.exact_record_distribution(4, steps); keys = np.array(list(P0.keys())); p = np.array(list(P0.values()))
def flipped(e):
    out = {}
    for k, pk in zip(map(tuple, keys), p):
        idx = [t for t in (3, 7) if k[t] == -1]
        for sub in itertools.product([0, 1], repeat=len(idx)):
            kk = list(k); w = pk
            for t, f in zip(idx, sub):
                if f: kk[t] = 1; w *= e
                else: w *= 1-e
            out[tuple(kk)] = out.get(tuple(kk), 0)+w
    return out
se = 1/np.sqrt(res['rerun']['shots']); best = None
for e in np.arange(0, 0.03, 0.0005):
    o, t3 = exact_corr(flipped(e), 8); c1 = np.sum((np.array(res['rerun']['one'])-o)**2)/se**2; c3 = np.sum((np.array(res['rerun']['three'])-t3)**2)/se**2
    if best is None or c1 < best[1]: best = (e, c1, c3, o.tolist(), t3.tolist())
res['readout_model'] = dict(e=best[0], chi2_one=best[1], chi2_three=best[2], one=best[3], three=best[4], chi2_one_null=float(np.sum(np.array(res['rerun']['one'])**2)/se**2), chi2_three_null=float(np.sum(np.array(res['rerun']['three'])**2)/se**2))
z = np.array(res['zz']['three']); tp = np.array(res['ideal_0.05']['three']); zm = np.array(res['main']['three'])
res['zz_fit'] = dict(slope_zz=float(z@tp/(tp@tp)), corr_zz=float(np.corrcoef(z, tp)[0, 1]), slope_main=float(zm@tp/(tp@tp)), slope_main_se=float(1/np.sqrt(res['main']['shots'])/np.sqrt(tp@tp)))
json.dump(res, open(sys.argv[2], 'w'), indent=1)
print({k: v for k, v in res['readout_model'].items() if k in ('e', 'chi2_one', 'chi2_three', 'chi2_one_null', 'chi2_three_null')}, res['zz_fit'], res['main']['layout'], res['main']['cz'], res['zz']['cz'])
