# Does the SYK4 excess vanish at dt = 1 also at larger N? (r1 showed SYK4/GUE/SYK2 -> 1.00 at dt >= 1 for N = 12, 14)
import os
import sys, json; sys.path.insert(0, '.'); from r1_robust import run
out = open('r5_dt1_largeN.jsonl', 'a')
for N in [16, 18, 20]:
    for model in ['SYK4', 'GUE']:
        for dt in [0.5, 1.0, 2.0]:
            for seed in [1, 2]:
                rec = run(N, model, seed, dt=dt, T=1200 if N < 20 else 800, nseq=120 if N < 20 else 60)
                out.write(json.dumps(rec)+'\n'); out.flush(); print(json.dumps(rec), flush=True)
