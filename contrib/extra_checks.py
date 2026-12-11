#!/usr/bin/env python3
"""Two side checks of the fixed-Haar result (see RESULTS.md, limitations 1 and 5).

    python contrib/extra_checks.py

1. Stationarity: runs ten times longer (3000 measurements, same circuits, same seeds) at n = 8 and 10, from
   data/long_runs_2026-12-09.jsonl, against the standard runs. If V(D+1) still drifted after 30 n measurements, the
   long runs would differ from the standard ones and would differ between their own time windows.
2. How common are slow circuits at L = 2n: seeds 13 and above at n = 10 and 12, from
   data/more_seeds_haar_2026-12-09.jsonl. These seeds were not used in the paper.

Prints tables and writes data/extra_checks.json.
"""
import collections, glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
jl = lambda p: [json.loads(l) for l in open(p) if l.strip().startswith('{')] if os.path.exists(p) else []
D = lambda f: os.path.join(HERE, 'data', f)
out = {}

std = {}
for f in ('fixed_haar_gatewise_2026-12-09.jsonl', 'fixed_haar_gatewise_small_n_2026-12-09.jsonl'):
    for r in jl(D(f)):
        if r['dtype'] == 'c128' and r['toff'] == 1000: std.setdefault((r['n'], r['L'], r['seed']), r)

# ---------------------------------------------------------------- 1. long runs
long = collections.defaultdict(list)
for r in jl(D('long_runs_2026-12-09.jsonl')): long[(r['n'], r['L'])].append(r)
if long: print('1. Runs of 3000 measurements against the standard runs (same circuits; the first 300 or 30 n measurements are the same trajectories)\n'
               '  n    L  circuits  standard mean   long mean +- sem    long - standard     stat err (long)  scatter beyond it   chi2 vs 1   last half - first half of the long window')
for (n, L), rs in sorted(long.items()):
    rs = [r for r in rs if (n, L, r['seed']) in std]
    if len(rs) < 2: continue
    v = np.array([r['V_ratio'] for r in rs]); e = np.array([r['V_err'] for r in rs]); s = np.array([std[(n, L, r['seed'])]['V_ratio'] for r in rs]); es = np.array([std[(n, L, r['seed'])]['V_err'] for r in rs])
    d = v - s; half = np.array([r['V_last_third'] - r['V_mid_third'] for r in rs]); sc2 = v.var(ddof=1) - np.mean(e**2)
    row = dict(n=n, L=L, circuits=len(rs), T=rs[0]['T'], standard_mean=s.mean(), long_mean=v.mean(), long_sem=v.std(ddof=1)/np.sqrt(len(v)), diff_mean=d.mean(), diff_sem=d.std(ddof=1)/np.sqrt(len(d)), diff_chi2=float(np.sum(d**2/(e**2 + es**2))),
               stat_err=float(np.sqrt(np.mean(e**2))), scatter=float(np.sqrt(max(sc2, 0))), chi2_vs_law=float(np.sum((v - 1)**2/e**2)), halves_diff=half.mean(), halves_sem=half.std(ddof=1)/np.sqrt(len(half)))
    out['long_n%d_L%d' % (n, L)] = {k: (round(float(x), 5) if isinstance(x, float) else x) for k, x in row.items()}
    print(' %2d  %3d    %2d       %.4f       %.4f +- %.4f   %+.4f +- %.4f      %.4f           %.4f         %6.1f / %d      %+.4f +- %.4f'
          % (n, L, len(rs), row['standard_mean'], row['long_mean'], row['long_sem'], row['diff_mean'], row['diff_sem'], row['stat_err'], row['scatter'], row['chi2_vs_law'], len(rs), row['halves_diff'], row['halves_sem']))
    worst = sorted(rs, key=lambda r: -abs(r['V_ratio'] - 1)/r['V_err'])[:3]
    print('        largest deviations: ' + '; '.join('seed %d: %.4f +- %.4f (standard run %.4f +- %.4f)' % (r['seed'], r['V_ratio'], r['V_err'], std[(n, L, r['seed'])]['V_ratio'], std[(n, L, r['seed'])]['V_err']) for r in worst))

# ---------------------------------------------------------------- 2. more seeds
more = collections.defaultdict(dict)
for r in jl(D('more_seeds_haar_2026-12-09.jsonl')): more[(r['n'], r['L'])].setdefault(r['seed'], r)
if more: print('\n2. Seeds not used in the paper (13 and above), standard settings\n'
               '  n    L  circuits (seeds)     mean +- sem       median   stat err  scatter beyond it   > 1+3 sigma    > 1.03    > 1.05      max (seed)   | paper seeds 1-12: mean, > 1.03')
for (n, L), d in sorted(more.items()):
    rs = [d[k] for k in sorted(d)]
    if len(rs) < 2: continue
    v = np.array([r['V_ratio'] for r in rs]); e = np.array([r['V_err'] for r in rs]); sc2 = v.var(ddof=1) - np.mean(e**2); hi = v - 1 > 3*e
    p = np.array([std[(n, L, s)]['V_ratio'] for s in range(1, 13) if (n, L, s) in std])
    row = dict(n=n, L=L, circuits=len(rs), seeds=[rs[0]['seed'], rs[-1]['seed']], mean=v.mean(), sem=v.std(ddof=1)/np.sqrt(len(v)), median=float(np.median(v)), stat_err=float(np.sqrt(np.mean(e**2))), scatter=float(np.sqrt(max(sc2, 0))),
               beyond_3sigma_above=int(hi.sum()), beyond_3sigma_below=int((1 - v > 3*e).sum()), above_1p03=int((v > 1.03).sum()), above_1p05=int((v > 1.05).sum()), max=float(v.max()), seed_of_max=rs[int(v.argmax())]['seed'],
               mean_without_above_1p03=float(v[v <= 1.03].mean()), sem_without_above_1p03=float(v[v <= 1.03].std(ddof=1)/np.sqrt((v <= 1.03).sum())), chi2_without_above_1p03=float(np.sum(((v - 1)/e)[v <= 1.03]**2)),
               m4_mean=float(np.mean([r['m4'] for r in rs])), m4_sem=float(np.std([r['m4'] for r in rs], ddof=1)/np.sqrt(len(rs))), m4_beta=rs[0]['m4_beta'])
    out['more_n%d_L%d' % (n, L)] = {k: (round(float(x), 5) if isinstance(x, float) else x) for k, x in row.items()}
    print(' %2d  %3d    %3d (%d-%d)      %.4f +- %.4f    %.4f    %.4f      %.4f           %3d           %3d       %3d      %.4f (%d)   | %s'
          % (n, L, len(rs), rs[0]['seed'], rs[-1]['seed'], row['mean'], row['sem'], row['median'], row['stat_err'], row['scatter'], row['beyond_3sigma_above'], row['above_1p03'], row['above_1p05'], row['max'], row['seed_of_max'],
             ('%.4f, %d of %d' % (p.mean(), (p > 1.03).sum(), len(p))) if len(p) else '-'))
    print('        without the circuits above 1.03: mean %.4f +- %.4f, chi2 against 1: %.1f / %d;  circuits more than 3 sigma below 1: %d;  m4 %.4f +- %.4f (Beta %.4f)'
          % (row['mean_without_above_1p03'], row['sem_without_above_1p03'], row['chi2_without_above_1p03'], (v <= 1.03).sum(), row['beyond_3sigma_below'], row['m4_mean'], row['m4_sem'], row['m4_beta']))
json.dump(out, open(D('extra_checks.json'), 'w'), indent=1)
if not out: print('no data yet (data/long_runs_2026-12-09.jsonl, data/more_seeds_haar_2026-12-09.jsonl)')
