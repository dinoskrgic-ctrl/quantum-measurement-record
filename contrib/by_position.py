#!/usr/bin/env python
"""Variance of the bias resolved by the measured qubit, from the per-step biases stored with --raw.

The cyclic protocol measures qubit a = t mod n at step t. For each circuit this script gives V(D+1) of the steps
that measure qubit a (statistics window: last two thirds, as everywhere), with an error from the scatter over
trajectories, and compares it with the one-step value 1 + D c_a^2 of onestep.py where that is stored.
"End" positions are a = 1, 2, n-2, n-1 (the measured qubit and the one measured before it both lie within three
sites of an end of the open chain); "interior" positions are 3 <= a <= n-3; a = 0 follows the measurement of
qubit n-1 and is listed separately.

  python contrib/by_position.py            # all files in data/raw; writes data/by_position.jsonl and prints the table
"""
import os, re, sys, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, 'data'); OUT = os.path.join(DATA, 'by_position.jsonl')

def groups(n): return dict(interior=list(range(3, n-2)), ends=[1, 2, n-2, n-1], wrap=[0])

def one_file(path):
    m = re.search(r'x_(\w+?)_n(\d+)_L(\d+)_s(\d+)_(c\d+)_toff(\d+)\.npy$', path); fam, n, L, seed, dtype, toff = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5), int(m.group(6))
    x = np.load(path); nseq, T = x.shape; D = 2**n; t = np.arange(T); keep = t >= T//3; x2 = x**2*(D + 1)
    rec = dict(fam=fam, n=n, L=L, seed=seed, dtype=dtype, toff=toff, nseq=nseq, T=T)
    per = [x2[:, keep & (t % n == a)].mean(1) for a in range(n)]            # per trajectory
    rec['V_pos'] = [float(p.mean()) for p in per]; rec['V_pos_err'] = [float(p.std(ddof=1)/np.sqrt(nseq)) for p in per]
    for name, pos in groups(n).items():
        p = x2[:, keep & np.isin(t % n, pos)].mean(1); rec['V_' + name] = float(p.mean()); rec['V_' + name + '_err'] = float(p.std(ddof=1)/np.sqrt(nseq))
    p = x2[:, keep].mean(1); rec['V_all'] = float(p.mean()); rec['V_all_err'] = float(p.std(ddof=1)/np.sqrt(nseq))
    return rec

def main():
    recs = {}
    for path in sorted(glob.glob(os.path.join(DATA, 'raw', 'x_*.npy'))):
        r = one_file(path); key = (r['fam'], r['n'], r['L'], r['seed'], r['dtype'])
        if r['dtype'] == 'c64' and (r['fam'], r['n'], r['L'], r['seed'], 'c128') in recs: continue      # precision checks: keep the double-precision run
        recs[key] = r
    recs = {k: v for k, v in recs.items() if not (k[4] == 'c64' and (k[0], k[1], k[2], k[3], 'c128') in recs)}
    one = {}
    p = os.path.join(DATA, 'onestep_haar.jsonl')
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l); one[(r['n'], r['L'], r['seed'])] = r
    with open(OUT, 'w') as f:
        for k in sorted(recs):
            r = recs[k]; o = one.get((r['n'], r['L'], r['seed']))
            if o is not None and 'Dc2_per_qubit' in o: r['onestep_pos'] = [1 + float(v) for v in o['Dc2_per_qubit']]
            f.write(json.dumps(r) + '\n')
    print('V(D+1) by measured qubit. "stat" = statistical error of the mean over circuits, from the scatter over trajectories; chi2 = sum over circuits of ((V - 1)/error)^2')
    print('  n    L  circuits |  interior (3 <= a <= n-3): mean +- stat (scatter/sqrt(N))   chi2    largest |  end positions (1, 2, n-2, n-1): mean   largest (seed)  |  a = 0: mean +- stat   chi2 | largest single position: value, one-step value (seed, a)')
    summary = {}
    for n, L in sorted({(k[1], k[2]) for k in recs}):
        rs = [recs[k] for k in sorted(recs) if (k[1], k[2]) == (n, L)]
        vi = np.array([r['V_interior'] for r in rs]); ei = np.array([r['V_interior_err'] for r in rs]); ve = np.array([r['V_ends'] for r in rs]); vw = np.array([r['V_wrap'] for r in rs]); ew = np.array([r['V_wrap_err'] for r in rs])
        j = int(np.argmax(ve)); big = max(((r['V_pos'][a], r['V_pos_err'][a], r.get('onestep_pos', [np.nan]*n)[a], r['seed'], a) for r in rs for a in range(n)), key=lambda z: z[0])
        sem = lambda v: v.std(ddof=1)/np.sqrt(len(v)) if len(v) > 1 else 0.0
        stat = lambda e: float(np.sqrt((e**2).sum())/len(e))
        print(' %2d  %3d    %2d     |      %.4f +- %.4f (%.4f)               %5.1f / %d   %.4f  |        %.4f                       %.3f (%d)      |  %.4f +- %.4f  %5.1f / %d | %.2f +- %.2f, %.2f (seed %d, a = %d)' % (
            n, L, len(rs), vi.mean(), stat(ei), sem(vi), (((vi - 1)/ei)**2).sum(), len(rs), vi.max(), ve.mean(), ve[j], rs[j]['seed'], vw.mean(), stat(ew), (((vw - 1)/ew)**2).sum(), len(rs), *big))
        summary['n%d_L%d' % (n, L)] = dict(circuits=len(rs), interior_mean=float(vi.mean()), interior_stat=stat(ei), interior_sem=float(sem(vi)), interior_chi2=float((((vi - 1)/ei)**2).sum()), interior_max=float(vi.max()),
                                          interior_err_per_circuit=float(ei.mean()), ends_mean=float(ve.mean()), ends_max=float(ve[j]), ends_max_seed=int(rs[j]['seed']), wrap_mean=float(vw.mean()), wrap_stat=stat(ew),
                                          wrap_chi2=float((((vw - 1)/ew)**2).sum()), largest_position=dict(V=big[0], err=big[1], onestep=None if np.isnan(big[2]) else big[2], seed=big[3], a=big[4]))
    # single positions against the one-step value
    pts = [(r['V_pos'][a], r['V_pos_err'][a], r['onestep_pos'][a], r['n'], r['L']) for r in recs.values() if 'onestep_pos' in r for a in range(r['n'])]
    if pts:
        print('single positions against the one-step value 1 + D c_a^2 (the term F is left out):')
        for n, L in sorted({(p[3], p[4]) for p in pts}):
            q = np.array([p[:3] for p in pts if (p[3], p[4]) == (n, L)]); c1 = (((q[:, 0] - 1)/q[:, 1])**2).sum(); c2 = (((q[:, 0] - q[:, 2])/q[:, 1])**2).sum()
            print('  n = %d, L = %d: %d positions, chi2 against 1: %.0f, against the one-step value: %.0f' % (n, L, len(q), c1, c2)); summary['n%d_L%d' % (n, L)].update(positions=len(q), pos_chi2_law=float(c1), pos_chi2_onestep=float(c2))
    independence(recs, summary)
    json.dump(summary, open(os.path.join(DATA, 'by_position_summary.json'), 'w'), indent=1)
    print('wrote', OUT)
    figure(recs, summary)

def independence(recs, summary):
    """Are the samples x^2 (D+1) at the interior qubits independent? For independent samples of variance v the
    variance of a trajectory mean over ns samples is v/ns and that of a time-step mean over nseq trajectories is
    v/nseq; both ratios are printed (1 = independent), with the scatter of the circuit means against its expectation."""
    print('independence of the interior samples (ratios: 1 = independent); m4 = E[x^4]/E[x^2]^2 of the interior steps')
    print('  n    L  circuits  var of one sample   trajectory means: ratio    time-step means: ratio      m4       scatter of circuit means, expected')
    for n, L in sorted({(k[1], k[2]) for k in recs}):
        o = []
        for k in sorted(recs):
            if (k[1], k[2]) != (n, L): continue
            r = recs[k]; path = os.path.join(DATA, 'raw', 'x_%s_n%d_L%d_s%d_%s_toff%d.npy' % (r['fam'], n, L, r['seed'], r['dtype'], r['toff']))
            x = np.load(path); nseq, T = x.shape; t = np.arange(T); keep = (t >= T//3) & np.isin(t % n, groups(n)['interior']); y = x[:, keep].astype(float)**2*(2**n + 1); ns = y.shape[1]; v = y.var()
            o.append((y.mean(), v, y.mean(1).var(ddof=1)*ns/v, y.mean(0).var(ddof=1)*nseq/v, (y**2).mean()/y.mean()**2, ns, nseq))
        o = np.array(o); N = len(o); se = lambda c: o[:, c].std(ddof=1)/np.sqrt(N) if N > 1 else 0.0; exp = float(np.sqrt(o[:, 1].mean()/(o[0, 5]*o[0, 6]))); sc = float(o[:, 0].std(ddof=1)) if N > 1 else 0.0
        print(' %2d  %3d    %2d        %.3f            %.3f +- %.3f            %.3f +- %.3f         %.3f +- %.3f     %.4f, %.4f' % (n, L, N, o[:, 1].mean(), o[:, 2].mean(), se(2), o[:, 3].mean(), se(3), o[:, 4].mean(), se(4), sc, exp))
        summary['n%d_L%d' % (n, L)].update(interior_sample_var=float(o[:, 1].mean()), interior_traj_ratio=float(o[:, 2].mean()), interior_traj_ratio_err=float(se(2)), interior_time_ratio=float(o[:, 3].mean()),
                                           interior_time_ratio_err=float(se(3)), interior_m4=float(o[:, 4].mean()), interior_m4_err=float(se(4)), interior_scatter=sc, interior_scatter_expected=exp)

def figure(recs, summary, n=16, seeds=(12, 2, 1)):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    INK = '#222222'; GREY = '#8a8a8a'; COL = ['#c2378e', '#2f6fde', '#8a8a8a']; MK = ['o', 's', 'D']; C = {2: '#6a4ce2', 4: '#f47230'}
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.frameon': False, 'font.family': 'serif',
                         'mathtext.fontset': 'cm', 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.3, width_ratios=[1.25, 1]))
    # (a) one size, three circuits, every measured qubit; linear in V(D+1) - 1 up to LIN, logarithmic above
    LIN = 0.1; L = 2*n; top = LIN; names = ['slowest circuit', 'slow at the other end', 'typical circuit']
    for k, seed in enumerate(seeds):
        r = next((v for key, v in recs.items() if (key[1], key[2], key[3]) == (n, L, seed)), None)
        if r is None: continue
        x = np.arange(n) + (k - 1)*0.18; y = np.array(r['V_pos']) - 1; top = max(top, y.max())
        a.errorbar(x, y, r['V_pos_err'], fmt=MK[k], color=COL[k], ms=3.2, lw=0.7, zorder=3 + (2 - k), label=names[k])
        if 'onestep_pos' in r: a.plot(x, np.array(r['onestep_pos']) - 1, ls='none', marker='_', color=INK, ms=7, mew=0.9, zorder=6, label='one-step formula' if k == 0 else None)
    a.axhline(0, color=INK, lw=0.7, zorder=1); a.set_yscale('symlog', linthresh=LIN, linscale=0.9); a.axhline(LIN, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ticks = [-0.1, -0.05, 0, 0.05, 0.1] + [t for t in (0.2, 0.5, 1, 2, 5, 10, 20) if t < 1.8*top]
    a.set_yticks(ticks); a.set_yticklabels(['%g' % (1 + t) for t in ticks]); a.minorticks_off(); a.set_ylim(-0.12, 1.8*top)
    a.set_xticks(range(0, n, 2)); a.set_xlabel('measured qubit $a$'); a.set_ylabel('$V(D+1)$ at measured qubit $a$')
    h, l = a.get_legend_handles_labels(); o = [i for i, t in enumerate(l) if t != 'one-step formula'] + [i for i, t in enumerate(l) if t == 'one-step formula']
    a.legend([h[i] for i in o], [l[i] for i in o], loc='center', bbox_to_anchor=(0.52, 0.78), fontsize=6.5, handletextpad=0.3, ncol=1); a.text(-0.2, 1.02, '(a)', transform=a.transAxes, fontsize=9)
    a.text(n/2, LIN*1.06, 'log scale above this line', ha='center', va='bottom', fontsize=6, color=GREY); a.text(0.99, 0.03, '$n=%d$, $L=2n$' % n, transform=a.transAxes, ha='right', fontsize=7)
    # (b) interior positions against n
    for m, off, mk in ((2, -0.15, 'o'), (4, 0.15, 's')):
        pts = sorted((int(k.split('_')[0][1:]), v) for k, v in summary.items() if int(k.split('_L')[1]) == m*int(k.split('_')[0][1:]) and v['circuits'] >= 6)
        if pts: b.errorbar([p[0] + off for p in pts], [p[1]['interior_mean'] for p in pts], [p[1]['interior_stat'] for p in pts], fmt=mk, color=C[m], ms=4.5, lw=0.9, capsize=1.8, label='$L=%dn$' % m)
    b.axhline(1, color=INK, lw=0.7, zorder=1); b.set_xlabel('number of qubits $n$'); b.set_ylabel('$V(D+1)$, qubits $3\\leq a\\leq n-3$'); b.set_ylim(0.992, 1.008); b.set_yticks([0.995, 1.0, 1.005]); b.set_yticklabels(['0.995', '1', '1.005'])
    b.set_xticks(sorted({int(k.split('_')[0][1:]) for k, v in summary.items() if v['circuits'] >= 6})); b.set_xlim(b.get_xticks()[0] - 1, b.get_xticks()[-1] + 1); b.legend(loc='upper right', fontsize=7, handletextpad=0.3); b.text(-0.22, 1.02, '(b)', transform=b.transAxes, fontsize=9)
    os.makedirs(os.path.join(HERE, 'figs'), exist_ok=True)
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, 'figs', 'fig_by_position.' + ext), bbox_inches='tight', dpi=300)
    print('wrote figs/fig_by_position.pdf, .png')

if __name__ == '__main__': main()
