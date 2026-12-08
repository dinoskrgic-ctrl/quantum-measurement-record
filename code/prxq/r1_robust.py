# Remaining robustness runs for the PRXQ paper (G6 dt + weak measurement; G3 SYK4 excess vs admixtures).
import os
# Monitored N-Majorana system, cyclic pair-parity measurements B_a, start: Haar-random pure state in the EVEN parity sector
# (= fixed-parity start; removes the slow sector-purification transient found in G1). Weak measurement: K_s = sqrt((1 + s*eta*B)/2).
# Prediction (sector-Haar typicality): E[<B>^2] = 2/(D+2), observed bias variance V = eta^2 E[<B>^2], I ~ V/(2 ln 2).
import sys, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core')); from fastsyk import syk_ham, gue_ham, bdiag, unitary
def ham(N, model, seed, eps):
    if model == 'GUE': return gue_ham(N, seed)
    if model.startswith('SYK4+GUE'): return syk_ham(N, 4, seed) + eps*gue_ham(N, seed+500)
    if model.startswith('SYK4+SYK2'): return syk_ham(N, 4, seed) + eps*syk_ham(N, 2, seed+500)
    return syk_ham(N, int(model[3]), seed)
def run(N, model, seed, dt=0.5, eta=1.0, eps=0.0, T=1500, nseq=200):
    H = ham(N, model, seed, eps); U = unitary(H, dt); Bd = bdiag(N); Q = N//2; D = len(U)
    par = np.array([bin(i).count('1') & 1 for i in range(D)]); even = par == 0
    r = np.random.default_rng(seed+11); psi = (r.normal(size=(nseq, D))+1j*r.normal(size=(nseq, D)))*even
    psi /= np.linalg.norm(psi, axis=1, keepdims=True); UT = U.T.copy()
    Vs, Bs, Is = [], [], []
    kp = [np.sqrt((1+eta*b)/2) for b in Bd]; km = [np.sqrt((1-eta*b)/2) for b in Bd]
    for t in range(T):
        psi = psi@UT; a = t % Q; b = Bd[a]; ev = np.sum(abs(psi)**2*b, 1); p = ((1+eta*ev)/2).clip(1e-12, 1-1e-12)
        if t >= T//2: Vs.append(np.mean((2*p-1)**2)); Bs.append(np.mean(ev**2)); Is.append(np.mean(1+p*np.log2(p)+(1-p)*np.log2(1-p)))
        o = r.random(nseq) < p; psi = np.where(o[:, None], psi*kp[a], psi*km[a]); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    V, EB, I = np.mean(Vs), np.mean(Bs), np.mean(Is); pred = 2/(D+2) if model != 'SYK2' else 1/(N-1)
    return dict(N=N, model=model, seed=seed, dt=dt, eta=eta, eps=eps, T=T, EB2_over_pred=EB/pred, V_over_eta2pred=V/(eta**2*pred), I2ln2_over_V=I*2*np.log(2)/V)
if __name__ == '__main__':
    mode = sys.argv[1]; out = open(f'r1_{mode}.jsonl', 'a')
    jobs = []
    if mode == 'dt':
        for N in [12, 14]:
            for model in ['GUE', 'SYK4', 'SYK2']:
                for dt in [0.1, 0.25, 0.5, 1.0, 2.0]:
                    for seed in [1, 2, 3]: jobs.append(dict(N=N, model=model, seed=seed, dt=dt))
    if mode == 'weak':
        for N in [12, 14]:
            for model in ['GUE', 'SYK4', 'SYK2']:
                for eta in [0.3, 0.6]:
                    for seed in [1, 2]: jobs.append(dict(N=N, model=model, seed=seed, eta=eta, T=3000 if eta < 0.5 else 1500))
    if mode == 'g3':
        for N in [14, 16]:
            for model in ['SYK4', 'SYK4+GUE', 'SYK4+SYK2', 'GUE']:
                for eps in ([0.0] if model in ('SYK4', 'GUE') else [0.3, 1.0]):
                    for seed in [1, 2, 3]: jobs.append(dict(N=N, model=model, seed=seed, eps=eps, T=1500))
    done = set()
    try:
        for l in open(f'r1_{mode}.jsonl'): r_ = json.loads(l); done.add((r_['N'], r_['model'], r_['seed'], r_['dt'], r_['eta'], r_['eps']))
    except FileNotFoundError: pass
    for j in jobs:
        jj = dict(dt=0.5, eta=1.0, eps=0.0); jj.update(j)
        if (jj['N'], jj['model'], jj['seed'], jj['dt'], jj['eta'], jj['eps']) in done: continue
        t0 = time.time(); rec = run(**j); rec['sec'] = round(time.time()-t0, 1); out.write(json.dumps(rec)+'\n'); out.flush()
        print(json.dumps(rec), flush=True)
