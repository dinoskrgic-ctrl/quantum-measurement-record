# Fine time-step scan: exact OTOC F(dt), exact one-step V_1, and the measured stationary V, for the finite-dt figure.
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_otoc_dt import analyse, kstep
from r1_robust import run
if __name__ == '__main__':
    mode = sys.argv[1]; out = open(sys.argv[2], 'a')
    if mode == 'exact':       # no sampling
        for N in [12, 16]:
            for model in ['GUE', 'SYK4']:
                for dt in np.round(np.concatenate([np.arange(0.05, 1.0, 0.05), np.arange(1.0, 3.01, 0.25)]), 3):
                    for seed in (1, 2):
                        out.write(json.dumps(analyse(N, model, seed, float(dt)))+'\n'); out.flush()
    if mode == 'measured':
        for N in [12, 16]:
            for model in ['GUE', 'SYK4']:
                for dt in [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 3.0]:
                    for seed in (1, 2):
                        r = run(N, model, seed, dt=dt, T=1500, nseq=300); out.write(json.dumps(r)+'\n'); out.flush()
    if mode == 'kstep':       # memory depth: V_k after a Haar start and k monitored steps, dt = 0.5
        for N in [12, 14, 16, 18, 20]:
            for model in ['SYK4', 'GUE']:
                Vk = kstep(N, model, 1, 0.5, kmax=5, nseq=3000 if N <= 16 else (1500 if N == 18 else 600))
                out.write(json.dumps(dict(N=N, model=model, dt=0.5, Vk=Vk))+'\n'); out.flush()
