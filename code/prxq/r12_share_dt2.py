# Two-point (linear) share of the predictable information at dt = 2 for chaotic Hamiltonians (ledger R4 follow-up).
# Prediction: sum_l c_l^2 = 1/n_kill with n_kill = D^2/4 (generic chaotic) or D^2/8 (Theta-odd chaotic dynamics such as SYK6,
# where Heisenberg evolution preserves the Theta-parity of operators and only half of the operator space is reachable from B).
# share = R^2 / V with R^2 from the exact record correlators (averaged channel); prediction 2/D (sum rule + typicality).
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))
from fastsyk import syk_ham, gue_ham, bdiag, unitary, record_corr
def share(N, model, seed, dt=2.0, L=32):
    H = gue_ham(N, seed) if model == 'GUE' else syk_ham(N, int(model[3]), seed); U = unitary(H, dt); Bd = bdiag(N); Q = N//2; D = len(U)
    G = record_corr(U, Bd, 2*L); R2, S2 = [], []
    for a in range(Q):
        times = list(range(-L, 0))
        def C(t1, t2):
            if t1 > t2: t1, t2 = t2, t1
            return G[(a+t1) % Q, t2-t1]
        S = np.array([[C(t1, t2) for t2 in times] for t1 in times]); c = np.array([C(t1, 0) for t1 in times])
        R2.append(c@np.linalg.solve(S, c)); S2.append(np.sum(c**2))
    Vt = 2/(D+2)
    return dict(N=N, model=model, seed=seed, dt=dt, R2=float(np.mean(R2)), sumc2=float(np.mean(S2)), share_over_2overD=float(np.mean(R2)/Vt/(2/D)),
                sumc2_times_D2over4=float(np.mean(S2)*D*D/4))
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    if len(sys.argv) > 2 and sys.argv[2] == 'many':     # many draws: mean of sum c^2 * D^2/4 -> 1 (GUE, SYK4), 2 (SYK6)
        for N in [12, 14, 16]:
            for model in ['GUE', 'SYK4', 'SYK6']:
                v = []
                for seed in range(101, 101+(24 if N < 16 else 12)):
                    r = share(N, model, seed); out.write(json.dumps(r)+'\n'); v.append(r['sumc2_times_D2over4'])
                print(N, model, 'mean sum c^2 * D^2/4 = %.2f +- %.2f' % (np.mean(v), np.std(v)/np.sqrt(len(v))), flush=True)
        sys.exit()
    for N in [8, 10, 12, 14, 16]:
        for model in ['GUE', 'SYK4', 'SYK6']:
            for seed in (1, 2, 3):
                rec = share(N, model, seed); out.write(json.dumps(rec)+'\n'); out.flush(); print(rec, flush=True)
