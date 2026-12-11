#!/usr/bin/env python3
"""Is the plateau of fixed matchgate circuits a function of a circuit property?  (Note for Sec. V; see RESULTS.md.)

For every fixed matchgate circuit of v6/code/e3_fixed_match.py (same seeds, same gates) this script computes, with no
sampling, the two-point sum of the record,

    s = 2 (N - 2) * mean over sites of sum_{l >= 1} c_l^2 ,        c_l = E[s_t s_{t-l}],

from the outcome-averaged (dephased) single-particle dynamics, exactly as code/prxq/g2_twopoint_share.corr_and_loss
does for SYK_2. The sum rule of Appendix E says s = 1 when the measured operator spreads evenly. The script joins s
with the sampled V(N-1) of the same circuit (v6/data and contrib/data/clean_matchgate_gates_*.jsonl, the latter
produced by the unmodified e3_fixed_match.py) and prints rank correlations.

    python contrib/matchgate_twopoint.py            # incremental: results are cached in contrib/data/matchgate_twopoint.jsonl
    python contrib/matchgate_twopoint.py sdist KIND N L NCIRC [S0]
                                                    # s alone (no sampling, any size) for seeds S0..S0+NCIRC-1,
                                                    # appended to contrib/data/matchgate_s_only.jsonl
"""
import collections, glob, json, os, sys, time
import numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip().startswith('{')]

def so4(r):                                   # as in e3_fixed_match.py
    Q, R = np.linalg.qr(r.normal(size=(4, 4))); Q = Q*np.sign(np.diag(R))
    if np.linalg.det(Q) < 0: Q[:, 0] *= -1
    return Q
def rotation(kind, n, L, seed):               # as e3_fixed_match.Rcirc: one brickwork period to the power L
    N = 2*n; r = np.random.default_rng(seed); g0 = so4(r); lay = []
    for off in (0, 1):
        O = np.eye(N)
        for i in range(off, n-1, 2): O[2*i:2*i+4, 2*i:2*i+4] = g0 if kind == 'clean' else so4(r)
        lay.append(O)
    return np.linalg.matrix_power(lay[1]@lay[0], L)
def twopoint_sum(R, steps=None):
    """mean over starting sites a of sum_l c_l^2: X = bilinear of site a, rotated by R each step; the measured pair of
    step l is site (a + l) mod n; its entry is c_l; then the entries with exactly one index in that pair are removed."""
    N = len(R); Q = N//2; steps = steps or 6*N; X = np.zeros((Q, N, N)); a = np.arange(Q); X[a, 2*a, 2*a+1] = 1; X[a, 2*a+1, 2*a] = -1; s = np.zeros(Q)
    for l in range(1, steps+1):
        X = R@X@R.T; k = (a + l) % Q; s += X[a, 2*k, 2*k+1]**2
        pr = np.zeros((Q, N), bool); pr[a, 2*k] = True; pr[a, 2*k+1] = True; X *= (pr[:, :, None] == pr[:, None, :])
    return float(s.mean())

SONLY = os.path.join(HERE, 'data', 'matchgate_s_only.jsonl')
def sdist(kind, n, L, ncirc, s0=1):
    done = {(r['kind'], r['n'], r['L'], r['seed']) for r in jl(SONLY)} if os.path.exists(SONLY) else set()
    with open(SONLY, 'a') as f:
        for seed in range(s0, s0 + ncirc):
            if (kind, n, L, seed) in done: continue
            t = time.time(); s = 2*(2*n - 2)*twopoint_sum(rotation(kind, n, L, seed))
            f.write(json.dumps(dict(kind=kind, n=n, L=L, seed=seed, twopoint_s=s, seconds=round(time.time() - t, 1))) + '\n'); f.flush()

def main():
    cache = os.path.join(HERE, 'data', 'matchgate_twopoint.jsonl'); done = {(r['kind'], r['n'], r['L'], r['seed'], r['source']): r for r in jl(cache)} if os.path.exists(cache) else {}
    todo = []
    stored = {}
    for f in ('fixed_dynamics_2026-12-07.jsonl', 'fixed_dynamics_2026-12-07_part2.jsonl', 'fixed_matchgate_longtime_2026-12-08.jsonl', 'clean_matchgate_deepL_2026-12-08.jsonl'):
        for r in jl(os.path.join(ROOT, 'v6', 'data', f)):
            if r.get('kind') in ('clean', 'dis') and r['L'] > 1: stored[(r['kind'], r['n'], r['L'], r['seed'])] = r      # later files (long runs) replace earlier ones
    todo += [dict(kind=k[0], n=k[1], L=k[2], seed=k[3], V_Nm1=r['V_Nm1'], ipr_times_N=r['ipr_times_N'], source='v6/data') for k, r in sorted(stored.items())]
    for f in sorted(glob.glob(os.path.join(HERE, 'data', 'clean_matchgate_gates_*.jsonl'))):
        todo += [dict(kind=r['kind'], n=r['n'], L=r['L'], seed=r['seed'], V_Nm1=r['V_Nm1'], ipr_times_N=r['ipr_times_N'], source='scan') for r in jl(f)]
    nmax = int(os.environ.get('NMAX', 64))
    with open(cache, 'a') as out:
        for r in sorted(todo, key=lambda r: (r['n'], r['source'], r['L'], r['seed'])):
            key = (r['kind'], r['n'], r['L'], r['seed'], r['source'])
            if key in done or r['n'] > nmax: continue
            r['twopoint_s'] = 2*(2*r['n'] - 2)*twopoint_sum(rotation(r['kind'], r['n'], r['L'], r['seed'])); done[key] = r; out.write(json.dumps(r) + '\n'); out.flush()
    by = collections.defaultdict(list)
    for r in done.values(): by[(r['source'], r['kind'], r['n'], r['L'])].append(r)
    print('source   kind    n    L  circuits | V(N-1): mean +- sem   median   10%-90%      max   within 10% of law | s: mean  median | Spearman(V, s)  Spearman(V, IPR)')
    summ = {}
    for key, rs in sorted(by.items()):
        V = np.array([r['V_Nm1'] for r in rs]); s = np.array([r['twopoint_s'] for r in rs]); ipr = np.array([r['ipr_times_N'] for r in rs])
        row = dict(circuits=len(rs), V_mean=V.mean(), V_sem=V.std(ddof=1)/np.sqrt(len(V)), V_median=np.median(V), V_q10=np.quantile(V, .1), V_q90=np.quantile(V, .9), V_max=V.max(), frac_within_10pc=np.mean(abs(V-1) < .1),
                   frac_below_1=np.mean(V < 1), s_mean=s.mean(), s_median=np.median(s), spearman_V_s=spearmanr(V, s)[0], spearman_V_ipr=spearmanr(V, ipr)[0])
        summ['%s_%s_n%d_L%d' % key] = {k: (round(float(v), 4) if k != 'circuits' else v) for k, v in row.items()}
        print('%-8s %-5s %3d %4d  %5d    |   %.3f +- %.3f      %.3f    %.2f-%.2f   %6.2f        %3.0f%%         |   %.2f    %.2f   |    %+.3f          %+.3f'
              % (key + (len(rs), row['V_mean'], row['V_sem'], row['V_median'], row['V_q10'], row['V_q90'], row['V_max'], 100*row['frac_within_10pc'], row['s_mean'], row['s_median'], row['spearman_V_s'], row['spearman_V_ipr'])))
    for src in ('v6/data', 'scan'):
        rs = [r for r in done.values() if r['source'] == src]
        if len(rs) > 2:
            V = np.array([r['V_Nm1'] for r in rs]); s = np.array([r['twopoint_s'] for r in rs]); m = s < 3; A = np.vstack([np.ones(m.sum()), s[m]]).T; c = np.linalg.lstsq(A, V[m], rcond=None)[0]
            summ['all_' + src] = dict(circuits=len(rs), spearman_V_s=round(float(spearmanr(V, s)[0]), 4), fit_s_below_3=[round(float(c[0]), 3), round(float(c[1]), 3)], fit_rms_residual=round(float(np.sqrt(np.mean((V[m]-A@c)**2))), 3), fit_circuits=int(m.sum()))
            print('all %d circuits of %s: Spearman(V, s) = %.3f; for s < 3 (%d circuits) V(N-1) = %.3f + %.3f s, rms residual %.3f' % (len(rs), src, spearmanr(V, s)[0], m.sum(), c[0], c[1], np.sqrt(np.mean((V[m]-A@c)**2))))
    # distribution of s alone: circuits of the sampled sets and of the s-only scans together (one entry per kind, n, L, seed)
    S = collections.defaultdict(dict)
    for r in list(done.values()) + (jl(SONLY) if os.path.exists(SONLY) else []): S[(r['kind'], r['n'], r['L'])][r['seed']] = r['twopoint_s']
    print('exact two-point sum s, all circuits (sampled or not):\nkind    n    L  circuits |  s: 10%    25%   median   75%    90%    mean    max  | fraction with s < 1.1')
    for key, d in sorted(S.items()):
        v = np.array(list(d.values()))
        if len(v) < 20: continue
        q = np.quantile(v, [.1, .25, .5, .75, .9]); summ['s_%s_n%d_L%d' % key] = dict(circuits=len(v), s_q10=round(q[0], 3), s_q25=round(q[1], 3), s_median=round(q[2], 3), s_q75=round(q[3], 3), s_q90=round(q[4], 3), s_mean=round(float(v.mean()), 3), s_max=round(float(v.max()), 2), frac_s_below_1p1=round(float(np.mean(v < 1.1)), 3))
        print('%-5s %3d %4d  %5d    |   %.3f  %.3f  %.3f  %.3f  %.3f  %6.3f  %6.1f |   %3.0f%%' % (key + (len(v),) + tuple(q) + (v.mean(), v.max(), 100*np.mean(v < 1.1))))
    json.dump(summ, open(os.path.join(HERE, 'data', 'matchgate_twopoint_summary.json'), 'w'), indent=1)
    # figure: V(N-1) against s
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.frameon': False, 'font.family': 'serif', 'mathtext.fontset': 'cm', 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(3.4, 2.9)); sty = [('scan', 'clean', '#257de0', 'o', 'clean, many gates'), ('v6/data', 'clean', '#f2a600', 's', 'clean, paper'), ('v6/data', 'dis', '#6a4ce2', '^', 'disordered, paper')]
    for src, kind, col, mk, lab in sty:
        rs = [r for r in done.values() if r['source'] == src and r['kind'] == kind]
        if rs: ax.plot([r['twopoint_s'] for r in rs], [r['V_Nm1'] for r in rs], mk, color=col, ms=2.2 if src == 'scan' else 3.4, alpha=0.45 if src == 'scan' else 0.95, mec='white' if src != 'scan' else col, mew=0.3, label=lab, zorder=2 if src == 'scan' else 3)
    ax.plot([1], [1], '+', color='#222222', ms=9, mew=1.0, zorder=5, label='law and sum rule'); ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'two-point sum $2(N-2)\sum_\ell c_\ell^2$ (exact)'); ax.set_ylabel('$V(N-1)$ (sampled)'); ax.legend(loc='upper left', fontsize=7, handletextpad=0.2)
    os.makedirs(os.path.join(HERE, 'figs'), exist_ok=True)
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, 'figs', 'fig_matchgate_twopoint.' + ext), bbox_inches='tight', dpi=300)
    print('wrote contrib/figs/fig_matchgate_twopoint.pdf and contrib/data/matchgate_twopoint_summary.json')
if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'sdist': sdist(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]) if len(sys.argv) > 6 else 1)
    else: main()
