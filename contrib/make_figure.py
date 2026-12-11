#!/usr/bin/env python3
"""Summary table and figure of the gate-by-gate runs.

    python contrib/make_figure.py

Reads contrib/data/fixed_haar_gatewise_*.jsonl (this work) and v6/data/figure_numbers.json (the paper's points),
prints one line per (n, L), writes contrib/data/summary.json and contrib/figs/fig_fixed_haar_vs_n.{pdf,png}.
"""
import collections, glob, json, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip().startswith('{')]
def ms(v): v = np.asarray(v, float); return float(v.mean()), float(v.std(ddof=1)/np.sqrt(len(v))) if len(v) > 1 else 0.0

rows = {}
for f in sorted(glob.glob(os.path.join(HERE, 'data', 'fixed_haar_gatewise_*.jsonl'))):
    for r in jl(f):
        if r['mode'] == 'cyc' and r['toff'] == 1000 and r['nseq'] >= 500: rows.setdefault((r['n'], r['L'], r['seed']), r)     # first occurrence
by = collections.defaultdict(list)
for (n, L, s), r in sorted(rows.items()): by[(n, L)].append(r)
paper = json.load(open(os.path.join(ROOT, 'v6', 'data', 'figure_numbers.json')))['haar_floquet']

summary = {}
print('  n    L  L/n  circuits  V(D+1) mean +- sem   median    max    stat err  scatter   chi2/dof vs 1   >3 sigma   last - mid third   m4 mean +- sem  (Beta, 3 - Beta)   I/I(m) - V(D+1)   precision')
for (n, L), rs in sorted(by.items()):
    v = np.array([r['V_ratio'] for r in rs]); e = np.array([r['V_err'] for r in rs]); m, se = ms(v)
    chi2 = float(np.sum(((v - 1)/e)**2)); out3 = int(np.sum(np.abs(v - 1) > 3*e))
    intr = float(np.sqrt(max(0.0, v.var(ddof=1) - np.mean(e**2)))) if len(v) > 1 else 0.0     # scatter between circuits beyond the statistical error
    drift = ms([r['V_last_third'] - r['V_mid_third'] for r in rs]); m4 = ms([r['m4'] for r in rs]); mb = rs[0]['m4_beta']
    di = ms([r['I_ratio'] - r['V_ratio'] for r in rs])
    summary['n%d_L%d' % (n, L)] = dict(n=n, L=L, circuits=len(rs), V_mean=round(m, 4), V_sem=round(se, 4), V_median=round(float(np.median(v)), 4), V_min=round(float(v.min()), 4), V_max=round(float(v.max()), 4),
        seed_of_max=int(rs[int(np.argmax(v))]['seed']), stat_err_per_circuit=round(float(e.mean()), 4), intrinsic_scatter=round(intr, 4), chi2_vs_law=round(chi2, 1), dof=len(rs), circuits_beyond_3sigma=out3,
        seeds_beyond_3sigma=[int(r['seed']) for r in rs if abs(r['V_ratio'] - 1) > 3*r['V_err']], last_minus_mid_third=[round(drift[0], 4), round(drift[1], 4)],
        m4_mean=round(m4[0], 4), m4_sem=round(m4[1], 4), m4_beta=round(mb, 5), m4_gap_beta_gauss=round(3 - mb, 6), m4_resolves_beta_from_gaussian=bool(m4[1] < (3 - mb)/2),
        I_minus_V=[float('%.2g' % di[0]), float('%.2g' % di[1])], dtype=rs[0]['dtype'], nseq=rs[0]['nseq'], T=rs[0]['T'],
        V_per_seed={int(r['seed']): [round(r['V_ratio'], 4), round(r['V_err'], 4)] for r in rs})
    print('%3d %4d %4.1f %6d      %.4f +- %.4f     %.4f  %.4f   %.4f    %.4f   %7.1f / %-2d      %2d        %+.4f +- %.4f   %.3f +- %.3f (%.4f, %.1e)   %+.1e          %s'
          % (n, L, L/n, len(rs), m, se, np.median(v), v.max(), e.mean(), intr, chi2, len(rs), out3, drift[0], drift[1], m4[0], m4[1], mb, 3 - mb, di[0], rs[0]['dtype']))
# single precision against double precision on the same trajectories (raw biases, if present on this machine)
pc = os.path.join(HERE, 'data', 'validation', 'precision_check.jsonl'); checks = []
for r in (jl(pc) if os.path.exists(pc) else []):
    d = rows.get((r['n'], r['L'], r['seed'])); f = os.path.join(HERE, 'data', 'raw', 'x_haar_n%d_L%d_s%d_%%s_toff1000.npy' % (r['n'], r['L'], r['seed']))
    if d is None or d['dtype'] != 'c128': continue
    c = dict(n=r['n'], L=r['L'], seed=r['seed'], V_c64=round(r['V_ratio'], 6), V_c128=round(d['V_ratio'], 6), V_err=round(d['V_err'], 4))
    if os.path.exists(f % 'c64') and os.path.exists(f % 'c128'):
        xa, xb = np.load(f % 'c128').astype(float), np.load(f % 'c64').astype(float); rms = np.sqrt(np.mean(xa**2)); same = np.all(np.abs(xa - xb) < 1e-2*rms, axis=1)
        c.update(trajectories=len(same), identical_records=int(same.sum()), max_dx_over_rms_x=float('%.2g' % (np.abs(xa - xb)[same].max()/rms)), rms_dx_over_rms_x=float('%.2g' % (np.sqrt(np.mean((xa - xb)[same]**2))/rms)))
    checks.append(c); print('single precision check:', c)
if checks: summary['precision_checks'] = checks
json.dump(summary, open(os.path.join(HERE, 'data', 'summary.json'), 'w'), indent=1)

# markdown table for RESULTS.md
with open(os.path.join(HERE, 'data', 'summary_table.md'), 'w') as f:
    f.write('| n | L | circuits | V(D+1), mean +- s.e.m. | median | max (seed) | stat. error per circuit | scatter beyond stat. error | chi2 against 1 / circuits | circuits beyond 3 sigma (seeds) | E[x^4]/V^2, mean +- s.e.m. | Beta value | 3 - Beta | precision |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n')
    for k, r in summary.items():
        if not k.startswith('n'): continue
        f.write('| %d | %d (%gn) | %d | %.4f +- %.4f | %.4f | %.4f (%d) | %.4f | %.4f | %.1f / %d | %d (%s) | %.3f +- %.3f | %.4f | %.1e | %s |\n' % (r['n'], r['L'], r['L']/r['n'], r['circuits'], r['V_mean'], r['V_sem'], r['V_median'], r['V_max'], r['seed_of_max'],
                r['stat_err_per_circuit'], r['intrinsic_scatter'], r['chi2_vs_law'], r['dof'], r['circuits_beyond_3sigma'], ', '.join(map(str, r['seeds_beyond_3sigma'])) or '-', r['m4_mean'], r['m4_sem'], r['m4_beta'], r['m4_gap_beta_gauss'], r['dtype']))
# ------------------------------------------------------------------ figure
C = {1: '#00b894', 2: '#6a4ce2', 4: '#f47230'}; MK = {1: '^', 2: 'o', 4: 's'}; INK = '#222222'; GREY = '#8a8a8a'
plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.frameon': False, 'font.family': 'serif',
                     'mathtext.fontset': 'cm', 'lines.markersize': 4, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.28))
ns = sorted({n for (n, L) in by}); off = {2: -0.16, 4: 0.16}
for ax in (a, b):
    ax.axhline(1, color=INK, lw=0.7, zorder=1); ax.set_xlabel('number of qubits $n$'); ax.set_xticks(range(4, max(ns + [12]) + 1, 2))
# (a) mean over circuits; a mean above the frame is drawn at the frame with an arrow and its value
YTOP = 1.085
def clipped(ax, x, v, e, **kw):
    inside = [(xx, vv, ee) for xx, vv, ee in zip(x, v, e) if vv < YTOP - 0.004]
    if inside: ax.errorbar([q[0] for q in inside], [q[1] for q in inside], [q[2] for q in inside], **kw)
    elif 'label' in kw: ax.errorbar([], [], [], **kw)
    for xx, vv, ee in zip(x, v, e):
        if vv >= YTOP - 0.004:
            ax.annotate('', xy=(xx, YTOP - 0.001), xytext=(xx, YTOP - 0.016), arrowprops=dict(arrowstyle='-|>', color=kw['color'], lw=0.9, mutation_scale=6))
            ax.text(xx - 0.25, YTOP - 0.008, '$%.2f\\pm%.2f$' % (vv, ee), ha='right', va='center', fontsize=6.5, color=INK)
for mult in (2, 4):
    pts = [(n, ms([r['V_ratio'] for r in by[(n, mult*n)]])) for n in ns if (n, mult*n) in by and len(by[(n, mult*n)]) >= 3]
    new = [(n, v) for n, v in pts if not (mult == 2 and n <= 12)]
    if new: clipped(a, [n + off[mult] for n, _ in new], [v[0] for _, v in new], [v[1] for _, v in new], fmt=MK[mult], color=C[mult], ms=4.5, lw=0.9, capsize=1.8, zorder=4,
                    label='this work, $L=%dn$' % mult)
pp = [(n, paper['n%d_L%d' % (n, 2*n)]) for n in (4, 6, 8, 10, 12) if 'n%d_L%d' % (n, 2*n) in paper]
a.errorbar([n + off[2] for n, _ in pp], [v[0] for _, v in pp], [v[1] for _, v in pp], fmt='o', mfc='white', color=C[2], ms=4.5, lw=0.9, capsize=1.8, zorder=3, label='paper, $L=2n$')
a.set_ylabel('$V(D+1)$, mean over circuits'); a.set_ylim(0.962, YTOP); a.set_xlim(3.2, max(ns + [12]) + 0.9); a.legend(loc='lower right', fontsize=7, handletextpad=0.3, ncol=1, borderaxespad=0.2)
a.annotate('law', xy=(5.0, 1.0), xytext=(0, -3), textcoords='offset points', ha='center', va='top', fontsize=6.5, color=GREY); a.text(-0.2, 1.02, '(a)', transform=a.transAxes, fontsize=9)
# (b) every circuit, with its statistical error. The axis is linear in V(D+1) - 1 up to LIN and logarithmic above it.
LIN = 0.02; top = LIN
for mult in (2, 4):
    first = True
    for n in ns:
        rs = by.get((n, mult*n), []) if n >= 8 else []
        if not rs: continue
        x = n + off[mult] + np.linspace(-0.11, 0.11, len(rs)) if len(rs) > 1 else [n + off[mult]]
        y = np.array([r['V_ratio'] for r in rs]) - 1; top = max(top, y.max())
        b.errorbar(x, y, [r['V_err'] for r in rs], fmt=MK[mult], color=C[mult], ms=2.2, lw=0.5, alpha=0.85, zorder=3, label=('$L=%dn$' % mult) if first else None); first = False
b.lines[0].set_ydata([0, 0]); b.set_yscale('symlog', linthresh=LIN, linscale=0.9); b.axhline(LIN, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)
ticks = [-0.02, -0.01, 0, 0.01, 0.02] + [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10) if t < 1.6*top]
b.set_yticks(ticks); b.set_yticklabels(['%g' % (1 + t) for t in ticks]); b.minorticks_off(); b.set_ylim(-0.024, max(0.06, 1.6*top))
b.set_ylabel('$V(D+1)$, single circuits'); b.legend(loc='upper left', fontsize=7, handletextpad=0.3); b.set_xlim(7, max(ns + [12]) + 1); b.set_xticks(range(8, max(ns + [12]) + 1, 2)); b.text(-0.2, 1.02, '(b)', transform=b.transAxes, fontsize=9)
b.text(13, LIN*1.04, 'log scale above this line', ha='center', va='bottom', fontsize=6, color=GREY)
os.makedirs(os.path.join(HERE, 'figs'), exist_ok=True)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, 'figs', 'fig_fixed_haar_vs_n.' + ext), bbox_inches='tight', dpi=300)
print('wrote contrib/figs/fig_fixed_haar_vs_n.pdf, .png and contrib/data/summary.json')
