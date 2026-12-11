# Figures of the v6 paper. Usage: python -I make_figures_v6.py <RECORD_v5> <RECORD_v6_work> <RECORD_v6>
import os, sys, re, json, glob, collections, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.special import digamma as psi
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # run as: python v6/code/make_figures_v6.py
D5 = os.path.join(ROOT, 'data/prxq'); DW = DR = os.path.join(ROOT, 'v6/data'); FIG = os.path.join(ROOT, 'paper/figs'); os.makedirs(FIG, exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip().startswith('{')]
Im = lambda m: 1-(psi(m+1)-psi(m/2+1))/np.log(2)
C = dict(chaos='#6a4ce2', GUE='#257de0', SYK4='#f47230', SYK6='#00b894', free='#c98a00', dis='#b5462c', clean='#c98a00', hw='#0f8a8a', theory='#222222', grey='#8a8a8a')
plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.frameon': False, 'font.family': 'serif',
                     'mathtext.fontset': 'cm', 'lines.markersize': 4, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
def ms(v): v = np.asarray(v, float); return v.mean(), (v.std(ddof=1)/np.sqrt(len(v)) if len(v) > 1 else 0.0)
# ---------------------------------------------------------------- data
fixed = jl(os.path.join(DW, 'fixed_dynamics_2026-12-07.jsonl'))
p2 = os.path.join(DR, 'fixed_dynamics_2026-12-07_part2.jsonl')
if os.path.exists(p2):
    extra = jl(p2); seen = set()
    for r in extra:                       # n = 12 Haar: three earlier draws (0.997, 1.018, 1.005); drop the short duplicate of seed 2
        if r.get('fam') == 'haar' and r['n'] == 12:
            if abs(r['V_ratio']-1.00302) < 1e-4: continue
            r['file'] = 'haar_12_24_cyc.jsonl'
            if r['seed'] == 1: continue   # already in part 1
        else: r['file'] = 'e3_%s_%d_%d.jsonl' % (r['kind'], r['n'], r['L'])
        fixed.append(r)
p3 = os.path.join(DR, 'fixed_haar_n12_2026-12-08.jsonl')   # n = 12 Haar: nine more circuits (seeds 4-12)
if os.path.exists(p3): fixed += jl(p3)
haar = collections.defaultdict(list); mg = collections.defaultdict(list)
for r in fixed:
    if r.get('fam') == 'haar': haar[(r['n'], r['L'])].append(r)
    elif 'kind' in r: mg[(r['kind'], r['n'], r['L'])].append(r['V_Nm1'])
lt = os.path.join(DR, 'fixed_matchgate_longtime_2026-12-08.jsonl')
if os.path.exists(lt):                    # long runs (T = 40n, statistics after 10n) replace the short runs at n = 16, 32;
    rows = jl(lt); new = collections.defaultdict(list)   # clean n = 64: 8 new circuits added to the 3 earlier ones
    for r in rows: new[(r['kind'], r['n'], r['L'])].append(r['V_Nm1'])
    for k, v in new.items():
        if k == ('clean', 64, 64): mg[k] = mg.get(k, []) + v
        else: mg[k] = v
def law_data():
    d = collections.defaultdict(list)
    for r in jl(os.path.join(D5, 'out_r9_law_dt2.jsonl')):
        if r['N'] >= 12: d[(r['model'], r['m'])].append((r['V'], r['I']))
    for f in ['r5_dt1_largeN.jsonl', 'r1_dt.jsonl']:
        if not os.path.exists(os.path.join(D5, f)): continue
        for r in jl(os.path.join(D5, f)):
            if r['dt'] == 2.0 and r['model'] in ('GUE', 'SYK4') and r['eta'] == 1 and r['eps'] == 0:
                D = 2**(r['N']//2); V = r['V_over_eta2pred']*2/(D+2); d[(r['model'], D//2)].append((V, r['I2ln2_over_V']*V/(2*np.log(2))))
    for r in jl(os.path.join(D5, 'out_r9_law_dt2_free.jsonl')): d[('free', r['m'])].append((r['V'], r['I']))
    return d

# ---------------------------------------------------------------- gate-by-gate simulations (contrib/), n up to 18, open chain and ring
CD = os.path.join(ROOT, 'contrib', 'data')
def cjl(name): return jl(os.path.join(CD, name)) if os.path.exists(os.path.join(CD, name)) else []
OPEN = collections.defaultdict(dict); RING = collections.defaultdict(dict)   # (n, L) -> seed -> (V(D+1), statistical error)
for r in cjl('fixed_haar_gatewise_small_n_2026-12-09.jsonl') + cjl('fixed_haar_gatewise_2026-12-09.jsonl'): OPEN[(r['n'], r['L'])][r['seed']] = (r['V_ratio'], r['V_err'])
for r in cjl('ring_haar_2026-12-09.jsonl'): RING[(r['n'], r['L'])][r['seed']] = (r['V_ratio'], r['V_err'])
BYPOS = {(r['n'], r['L'], r['seed']): r for r in cjl('by_position.jsonl') if r.get('dtype', 'c128') == 'c128' or r['n'] == 18}
def symlog_v(ax, lin, top):
    ax.set_yscale('symlog', linthresh=lin, linscale=0.9)
    ticks = [-0.02, -0.01, 0, 0.01, 0.02] if lin <= 0.02 else [-0.1, -0.05, 0, 0.05, 0.1]
    ticks += [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if t > lin and t < 1.8*top]
    ax.set_yticks(ticks); ax.set_yticklabels(['%g' % (1 + t) for t in ticks]); ax.minorticks_off()
    ax.axhline(lin, color=C['grey'], lw=0.4, ls=(0, (2, 2)), zorder=1)
for L in (12, 48):
    if (12, L) in OPEN and (12, L) not in haar: haar[(12, L)] = [dict(V_ratio=v[0], I_ratio=v[0]) for v in OPEN[(12, L)].values()]
LAW = law_data()
summary = {}
# ---------------------------------------------------------------- Fig. 1
def fig1():
    fig = plt.figure(figsize=(3.4, 3.75)); gs = fig.add_gridspec(2, 1, height_ratios=[0.9, 1.3], hspace=0.12)
    ax = fig.add_subplot(gs[0]); ax.set_xlim(-0.6, 10.4); ax.set_ylim(-1.75, 6.3); ax.axis('off'); n = 6
    for q in range(n): ax.plot([0.0, 9.9], [q, q], color='#555555', lw=0.55, zorder=0); ax.text(-0.15, q, r'$%d$' % (n-q), ha='right', va='center', fontsize=6, color='#555555')
    rng = np.random.default_rng(3); s = [1, -1, -1, 1]
    for t in range(4):
        x0 = 0.35+2.4*t
        ax.add_patch(FancyBboxPatch((x0, -0.42), 1.25, n-0.16, boxstyle='round,pad=0.02,rounding_size=0.12', fc='#efeafd', ec=C['chaos'], lw=0.7, zorder=1))
        for layer in range(2):
            for j in range(layer, n-1, 2):
                ax.add_patch(Rectangle((x0+0.18+0.5*layer, n-1-j-1-0.25), 0.36, 1.5, fc='white', ec=C['chaos'], lw=0.5, zorder=2))
        ax.text(x0+0.62, n-0.25, r'$U_F$', ha='center', va='bottom', fontsize=8, color=C['chaos'])
        q = n-1-t; xm = x0+1.68
        ax.add_patch(FancyBboxPatch((xm-0.27, q-0.27), 0.54, 0.54, boxstyle='round,pad=0.02,rounding_size=0.08', fc='white', ec='#222222', lw=0.7, zorder=3))
        ax.text(xm, q, r'$Z$', ha='center', va='center', fontsize=6.5, zorder=4); ax.plot([xm, xm], [q-0.3, -0.95], color='#222222', lw=0.5, ls=':', zorder=0)
        ax.text(xm, -1.35, r'$%s$' % ('+1' if s[t] > 0 else '-1'), ha='center', va='center', fontsize=7.5)
    ax.text(9.95, -1.35, r'$\cdots$', ha='center', va='center'); ax.text(-0.55, -1.35, r'$s$:', ha='left', va='center', fontsize=8)
    ax.text(-0.6, 6.25, '(a)', fontsize=8, va='top')
    ax = fig.add_subplot(gs[1]); nn = np.arange(2, 66)
    ax.plot(nn, Im(2.0**nn), '-', color=C['chaos'], lw=1.0); ax.plot(nn, Im(2.0*nn-2), '-', color=C['free'], lw=1.0)
    ax.text(15, 3e-4, r'chaotic, $m=D=2^n$', color=C['chaos'], fontsize=7)
    ax.text(14, 0.11, r'free, $m=N-2=2n-2$', color=C['free'], fontsize=7, rotation=-11)
    ns = sorted(n for (n, L) in OPEN if L == 4*n and n >= 6); I = [np.mean([v[0] for v in OPEN[(n, 4*n)].values()])*Im(2.0**n) for n in ns]   # I/I(m) = V(D+1) at these sizes
    ax.plot(ns, I, 'o', color=C['chaos'], mec='white', mew=0.3, ms=4.5, label='fixed chaotic circuit')
    ks = sorted(k for k in LAW if k[0] == 'free'); ax.plot([(k[1]+2)/2 for k in ks], [np.mean([x[1] for x in LAW[k]]) for k in ks], 'D', color=C['free'], mfc='white', mew=0.8, ms=4, label=r'free Hamiltonian (SYK$_2$)')
    nc = [n for n in (8, 16, 32, 64) if cjl('clean_matchgate_gates_n%d_L%d.jsonl' % (n, 2*n))]
    vc = [np.median([r['V_Nm1'] for r in cjl('clean_matchgate_gates_n%d_L%d.jsonl' % (n, 2*n))]) for n in nc]
    ax.plot(nc, [v/(2*n-1)/(2*np.log(2)) for v, n in zip(vc, nc)], 's', color=C['dis'], mec='white', mew=0.3, ms=4.3, label='fixed free circuit')
    ax.set_yscale('log'); ax.set_xscale('log', base=2); ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels(['2', '4', '8', '16', '32', '64']); ax.minorticks_off()
    ax.set_ylim(1e-6, 0.4); ax.set_xlim(1.8, 72); ax.set_xlabel(r'number of qubits $n$'); ax.set_ylabel(r'predictable information $I$ (bits)')
    ax.legend(fontsize=6.3, loc='lower left', bbox_to_anchor=(0.0, 0.08), handletextpad=0.2, labelspacing=0.25); ax.text(0.96, 0.04, '(b)', transform=ax.transAxes, fontsize=8, ha='right')
    fig.savefig(os.path.join(FIG, 'fig1_overview.pdf'), bbox_inches='tight'); plt.close(fig)
# ---------------------------------------------------------------- Fig. 2: fixed chaotic dynamics
def fig2():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.36, width_ratios=[1, 1.1, 1.25])); ax = axs[0]
    ramp = {4: '#c9bff3', 6: '#a495ea', 8: '#806ae0', 10: '#5a40c9', 12: '#2f1d8a'}; mk = {4: 'o', 6: 's', 8: '^', 10: 'D', 12: 'v'}; tab = {}
    for n in sorted(ramp):
        Ls = sorted(L for (m, L) in haar if m == n); x = [L/n for L in Ls]; y = [ms([r['V_ratio'] for r in haar[(n, L)]]) for L in Ls]
        ax.errorbar(x, [v[0] for v in y], [v[1] for v in y], fmt=mk[n]+'-', color=ramp[n], mec='white', mew=0.3, lw=0.8, label=r'$n=%d$' % n)
        for L, v in zip(Ls, y): tab['n%d_L%d' % (n, L)] = (round(v[0], 4), round(v[1], 4), len(haar[(n, L)]))
    summary['haar_floquet'] = tab
    ax.axhline(1, color=C['theory'], lw=0.6); ax.set_xscale('log', base=2); ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(['1/2', '1', '2', '4']); ax.minorticks_off()
    ax.set_xlabel(r'periods between measurements, $L/n$'); ax.set_ylabel(r'$V\,(D+1)$, mean over circuits'); ax.legend(fontsize=6, loc='upper right', handletextpad=0.2, labelspacing=0.2); ax.text(0.45, 0.9, '(a)', transform=ax.transAxes)
    # (b) single circuits: open chain at L = 2n and 4n, ring at L = 2n
    ax = axs[1]; LIN = 0.02; top = 0.05; t2 = {}
    for data, mult, lab, col, mkk, mfc, dx in [(OPEN, 2, r'open, $L=2n$', C['chaos'], 'o', None, -0.35), (OPEN, 4, r'open, $L=4n$', C['SYK4'], 's', None, 0.0), (RING, 2, r'ring, $L=2n$', C['theory'], 'o', 'white', 0.35)]:
        first = True
        for n in range(8, 19, 2):
            d = data.get((n, mult*n), {})
            if not d: continue
            v = np.array([d[k][0] for k in sorted(d)]) - 1; e = np.array([d[k][1] for k in sorted(d)]); top = max(top, v.max())
            ax.errorbar(n + dx + np.zeros(len(v)), v, e, fmt=mkk, color=col, mfc=mfc or col, mec=col if mfc else 'white', mew=0.6 if mfc else 0.2, ms=2.8, lw=0.5, alpha=0.9, label=lab if first else None); first = False
            t2['%s_n%d_L%dn' % ('ring' if data is RING else 'open', n, mult)] = dict(circuits=len(v), mean=round(float(v.mean()+1), 4), max=round(float(v.max()+1), 4))
    summary['single_circuits'] = t2
    ax.axhline(0, color=C['theory'], lw=0.6); symlog_v(ax, LIN, top); ax.set_ylim(-0.025, 1.8*top); ax.set_xticks(range(8, 19, 2)); ax.set_xlabel(r'number of qubits $n$'); ax.set_ylabel(r'$V\,(D+1)$, single circuits')
    ax.legend(fontsize=6, loc='upper left', handletextpad=0.2, labelspacing=0.2); ax.text(0.9, 0.04, '(b)', transform=ax.transAxes)
    # (c) one size resolved by measured qubit, with the one-step formula
    ax = axs[2]; n = 16; LIN = 0.1; top = 0.1
    for k, (seed, lab, col, mkk) in enumerate([(12, 'slowest circuit', '#c2378e', 'o'), (2, 'slow at the other end', '#2f6fde', 's'), (1, 'typical circuit', C['grey'], 'D')]):
        r = BYPOS.get((n, 2*n, seed))
        if r is None: continue
        x = np.arange(1, n+1) + (k-1)*0.2; y = np.array(r['V_pos'])-1; top = max(top, y.max())
        ax.errorbar(x, y, r['V_pos_err'], fmt=mkk, color=col, ms=2.6, lw=0.6, zorder=3+(2-k), label=lab)
        if 'onestep_pos' in r: ax.plot(x, np.array(r['onestep_pos'])-1, ls='none', marker='_', color=C['theory'], ms=6, mew=0.8, zorder=6, label='one-step formula' if k == 0 else None)
    ax.axhline(0, color=C['theory'], lw=0.6); symlog_v(ax, LIN, top); ax.set_ylim(-0.12, 1.8*top); ax.set_xticks([1, 4, 7, 10, 13, 16]); ax.set_xlabel(r'measured qubit $a$ ($n=16$, $L=2n$)'); ax.set_ylabel(r'$V\,(D+1)$ at qubit $a$')
    ax.legend(fontsize=5.8, loc='upper center', handletextpad=0.2, labelspacing=0.2); ax.text(0.9, 0.04, '(c)', transform=ax.transAxes)
    fig.savefig(os.path.join(FIG, 'fig2_fixed_chaotic.pdf'), bbox_inches='tight'); plt.close(fig)
# ---------------------------------------------------------------- Fig. 7 (appendix): Hamiltonians and the shape of the bias distribution
def fig7():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw=dict(wspace=0.3)); ax = axs[0]
    for model, lab, mkk in [('GUE', 'GUE', 'o'), ('SYK4', r'SYK$_4$', 's'), ('SYK6', r'SYK$_6$', '^')]:
        ks = sorted(k for k in LAW if k[0] == model); m = np.array([k[1] for k in ks]); I = [ms([x[1] for x in LAW[k]]) for k in ks]
        ax.errorbar(m, [i[0]/Im(k) for i, k in zip(I, m)], [i[1]/Im(k) for i, k in zip(I, m)], fmt=mkk, color=C[model], mec='white', mew=0.3, lw=0.6, label=lab+r', $dt=2$')
    ns = sorted(n for (n, L) in haar if L == 2*n); y = [ms([r['I_ratio'] for r in haar[(n, 2*n)]]) for n in ns]
    ax.errorbar([2.0**n for n in ns], [v[0] for v in y], [v[1] for v in y], fmt='v', color=C['chaos'], mec='#222222', mew=0.4, lw=0.6, label=r'Floquet, $L=2n$')
    ax.axhline(1, color=C['theory'], lw=0.6); ax.set_xscale('log'); ax.set_ylim(0.93, 1.07); ax.set_xlabel(r'$m$'); ax.set_ylabel(r'$I/I(m)$'); ax.legend(fontsize=5.8, loc='lower right', handletextpad=0.2, labelspacing=0.2); ax.text(0.04, 0.9, '(a)', transform=ax.transAxes)
    ax = axs[1]; mm = np.geomspace(14, 5000, 100); ax.plot(mm, 2*np.log(2)*(mm+1)*Im(mm)-1, '-', color=C['theory'], lw=0.8, label='Beta law')
    q = collections.defaultdict(list)
    for f in ['r5_dt1_largeN.jsonl', 'r1_dt.jsonl']:
        if not os.path.exists(os.path.join(D5, f)): continue
        for r in jl(os.path.join(D5, f)):
            if r['dt'] >= 1.0 and r['model'] in ('GUE', 'SYK4') and r['eta'] == 1 and r['eps'] == 0: q[(r['model'], 2**(r['N']//2-1))].append(r['I2ln2_over_V'])
    for (model, m), v in LAW.items():
        if model in ('GUE', 'SYK4', 'SYK6'): q[(model, m)] += [2*np.log(2)*x[1]/x[0] for x in v]
    for model, lab, mkk in [('GUE', 'GUE', 'o'), ('SYK4', r'SYK$_4$', 's'), ('SYK6', r'SYK$_6$', '^')]:
        ks = sorted(k for k in q if k[0] == model); ax.plot([k[1] for k in ks], [np.mean(q[k])-1 for k in ks], mkk, color=C[model], mec='white', mew=0.3)
    fl = [(2.0**n, np.mean([2*np.log(2)*r['I_ratio']*Im(2.0**n)*(2.0**n+1)/r['V_ratio'] for r in haar[(n, 2*n)]])-1) for n in ns]
    ax.plot([a for a, b in fl], [b for a, b in fl], 'v', color=C['chaos'], mec='#222222', mew=0.4)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$m$'); ax.set_ylabel(r'$2\ln 2\,I/V-1$'); ax.legend(fontsize=6, loc='lower left'); ax.text(0.9, 0.9, '(b)', transform=ax.transAxes)
    fig.savefig(os.path.join(FIG, 'fig7_hamiltonians.pdf'), bbox_inches='tight'); plt.close(fig)
# ---------------------------------------------------------------- Fig. 4: free dynamics
def fig4():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.36)); ax = axs[0]; tab = {}
    for kind, L, lab, col, mkk, mfc in [('dis', 'n', 'disordered, $L=n$', C['dis'], 's', 'white'), ('dis', '2n', 'disordered, $L=2n$', C['dis'], 's', None)]:
        ns = sorted(n for (k, n, LL) in mg if k == kind and LL == (n if L == 'n' else 2*n))
        y = [ms(mg[(kind, n, n if L == 'n' else 2*n)]) for n in ns]
        for n, v in zip(ns, y): tab['%s_n%d_L%s' % (kind, n, L)] = (round(v[0], 3), round(v[1], 3))
        ax.errorbar(np.array(ns)*(1.04 if L == '2n' else 1), [v[0] for v in y], [v[1] for v in y], fmt=mkk+'-', color=col, mfc=mfc or col, mec=col if mfc else 'white', mew=0.7 if mfc else 0.3, lw=0.8, label=lab)
    cg = {}                                                   # clean circuits: many gates per size (contrib), L = 2n
    for n in (8, 16, 32, 64):
        v = [r['V_Nm1'] for r in cjl('clean_matchgate_gates_n%d_L%d.jsonl' % (n, 2*n))]
        if v: cg[n] = np.percentile(v, [25, 50, 75]); tab['clean_many_n%d_L2n' % n] = dict(gates=len(v), q25=round(float(cg[n][0]), 3), median=round(float(cg[n][1]), 3), q75=round(float(cg[n][2]), 3), mean=round(float(np.mean(v)), 3))
    if cg:
        ns = sorted(cg); ax.errorbar(np.array(ns)*0.96, [cg[n][1] for n in ns], [[cg[n][1]-cg[n][0] for n in ns], [cg[n][2]-cg[n][1] for n in ns]], fmt='o', color=C['clean'], mec='white', mew=0.3, lw=0.8, capsize=1.5, label='clean, $L=2n$ (median, quartiles)')
    summary['fixed_matchgate'] = tab
    ks = sorted(k for k in LAW if k[0] == 'free'); y = [ms([x[0]*(k[1]+1) for x in LAW[k]]) for k in ks]
    ax.errorbar([(k[1]+2)/2 for k in ks], [v[0] for v in y], [v[1] for v in y], fmt='D', color=C['grey'], mfc='white', mew=0.8, lw=0.6, label=r'SYK$_2$ Hamiltonian, $dt=2$')
    ax.axhline(1, color=C['theory'], lw=0.6)
    ax.set_xscale('log', base=2); ax.set_xticks([4, 8, 16, 32, 64]); ax.set_xticklabels(['4', '8', '16', '32', '64']); ax.minorticks_off(); ax.set_ylim(0.6, 4.4)
    ax.set_xlabel(r'number of qubits $n$'); ax.set_ylabel(r'$V\,(N-1)$'); ax.legend(fontsize=5.6, loc='upper left', handletextpad=0.2, labelspacing=0.2); ax.text(0.6, 0.88, '(a)', transform=ax.transAxes)
    # (b) sampled V(N-1) against the exact two-point sum of the same circuit
    ax = axs[1]; rows = cjl('matchgate_twopoint.jsonl')
    sc = [(r['twopoint_s'], r['V_Nm1']) for r in rows if r.get('source') == 'scan' and 'V_Nm1' in r]
    pc = [(r['twopoint_s'], r['V_Nm1'], r['kind']) for r in rows if r.get('source') == 'v6/data' and 'V_Nm1' in r]
    if sc: ax.plot([a for a, b in sc], [b for a, b in sc], '.', color=C['clean'], ms=2.2, alpha=0.45, mew=0, label='clean, many gates')
    for kind, lab, col, mkk in [('clean', 'clean', C['clean'], 's'), ('dis', 'disordered', C['dis'], '^')]:
        q = [(a, b) for a, b, k in pc if k == kind]
        if q: ax.plot([a for a, b in q], [b for a, b in q], mkk, color=col, mec='white', mew=0.3, ms=3.2, label=lab + ', circuits of (a)')
    ax.plot([1], [1], '+', color=C['theory'], ms=8, mew=1.0, label='law and sum rule')
    if sc:
        from scipy.stats import spearmanr
        summary['matchgate_twopoint'] = dict(spearman_scan=round(float(spearmanr([a for a, b in sc], [b for a, b in sc])[0]), 3), spearman_paper=round(float(spearmanr([a for a, b, k in pc], [b for a, b, k in pc])[0]), 3), n_scan=len(sc), n_paper=len(pc))
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.4, 200); ax.set_ylim(0.6, 60)
    ax.set_xlabel(r'two-point sum $s=2(N-2)\sum_\ell c_\ell^2$'); ax.set_ylabel(r'$V\,(N-1)$'); ax.legend(fontsize=5.6, loc='upper left', handletextpad=0.2, labelspacing=0.2); ax.text(0.88, 0.05, '(b)', transform=ax.transAxes)
    ax = axs[2]
    for name, lab, mfc in [('out_syk2.txt', r'SYK$_2$', C['free']), ('out_haar.txt', r'fresh $SO(N)$ steps', 'white')]:
        N, sh = [], []
        for l in open(os.path.join(D5, name)):
            m = re.search(r'N=\s*(\d+).*R2/V=([\d.]+)%', l)
            if m: N.append(int(m.group(1))); sh.append(float(m.group(2))/100)
        ax.plot(N, sh, 'D', color=C['free'], mfc=mfc, mew=0.7, label=lab)
    NN = np.geomspace(8, 100, 100); ax.plot(NN, (NN-1)/(2*(NN-2)), '-', color=C['free'], lw=0.8)
    conv = lambda S, N: S*2*(2**(N//2)+2)/2**N; pts = collections.defaultdict(dict); sh = collections.defaultdict(list)
    for r in jl(os.path.join(D5, 'out_r12_share_dt2_many.jsonl')): sh[(r['model'], r['N'])].append(r['sumc2_times_D2over4'])
    for (model, N), v in sh.items():
        if model == 'SYK6' or (model == 'SYK4' and N == 16): pts[model][N] = ms(v)
    if os.path.exists(os.path.join(D5, 'out_r17_sumrule_check.jsonl')):
        for r in jl(os.path.join(D5, 'out_r17_sumrule_check.jsonl')): pts[{'gue': 'GUE', 'syk4': 'SYK4', 'fresh': 'fresh'}[r['kind']]][r['N']] = (r['mean'], r['se'])
    for model, lab, col, mkk, mfc, dx in [('fresh', 'fresh Haar steps', C['grey'], 'o', 'white', 0.97), ('GUE', 'GUE', C['GUE'], 'o', C['GUE'], 0.99), ('SYK4', r'SYK$_4$', C['SYK4'], 's', C['SYK4'], 1.01), ('SYK6', r'SYK$_6$', C['SYK6'], '^', C['SYK6'], 1.03)]:
        Ns = sorted(pts[model])
        if Ns: ax.errorbar(np.array(Ns)*dx, [conv(pts[model][n][0], n) for n in Ns], [conv(pts[model][n][1], n) for n in Ns], fmt=mkk, color=col, mfc=mfc, mec=col if mfc == 'white' else 'white', mew=0.6 if mfc == 'white' else 0.3, lw=0.6, label=lab)
    NN = np.linspace(11, 17, 50); D = 2**(NN/2); ax.plot(NN, 2*(D+2)/D**2, '-', color=C['theory'], lw=0.8); ax.plot(NN, 4*(D+2)/D**2, '--', color=C['SYK6'], lw=0.8)
    ax.text(17.5, 2*258/256**2*0.75, r'$2/D$', fontsize=7); ax.text(17.5, 4*258/256**2*1.15, r'$4/D$', fontsize=7, color='#007a62'); ax.text(40, 0.62, r'$\frac{N-1}{2(N-2)}$', fontsize=8)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xticks([8, 16, 32, 64]); ax.set_xticklabels(['8', '16', '32', '64']); ax.minorticks_off()
    ax.set_xlabel(r'number of Majorana modes $N$'); ax.set_ylabel('two-point share of $V$'); ax.set_ylim(4e-3, 1.6); ax.legend(fontsize=5.6, loc='center right', handletextpad=0.2, labelspacing=0.2); ax.text(0.04, 0.06, '(c)', transform=ax.transAxes)
    fig.savefig(os.path.join(FIG, 'fig4_free.pdf'), bbox_inches='tight'); plt.close(fig)
# ---------------------------------------------------------------- Fig. 5: symmetry on hardware
def fig5():
    a = json.load(open(os.path.join(DR, 'hw_A_corr.json'))); fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.85), gridspec_kw=dict(wspace=0.5, width_ratios=[1, 1]))
    ax = axs[0]; t = np.arange(1, 9); se = 1/np.sqrt(a['rerun']['shots'])
    ax.axhline(0, color=C['theory'], lw=0.5)
    rc = sorted(glob.glob(os.path.join(ROOT, 'contrib/data/hw/readout_ibm_kingston_*_analysis.json')))
    if rc:   # direct readout check of 11 Dec (UTC): experiment A and single-measurement readout in one job
        r = json.load(open(rc[-1])); lay = r['layout']; sg = {x['physical']: x for x in r['single']}; se2 = 1/np.sqrt(r['A_shots'])
        ax.errorbar(t-0.17, a['rerun']['one'], se, fmt='o', color=C['hw'], mec='white', mew=0.3, ms=3.5, lw=0.7, label='7 Dec')
        ax.errorbar(t+0.17, r['A_one_point'], se2, fmt='s', color=C['SYK4'], mec='white', mew=0.3, ms=3.2, lw=0.7, label='11 Dec')
        ra = [sg[lay[(k-1) % 4]]['asym'] for k in t]
        ax.plot(t+0.17, ra, '_', color='#222222', ms=7, mew=1.0, label='readout, 11 Dec')
        for k in t: ax.text(k, 0.0305, str(lay[(k-1) % 4]), ha='center', va='bottom', fontsize=5.2, color='#555555')
        summary['hw_readout_check'] = dict(file=os.path.basename(rc[-1]), A_one=r['A_one_point'], A_shots=r['A_shots'], single={q: (sg[q]['asym'], sg[q]['asym_se']) for q in lay}, protocol=[(x['t'], x['physical'], x['asym'], x['asym_se']) for x in r['protocol']])
        ax.set_ylim(-0.026, 0.03)
    else:
        ax.errorbar(t, a['rerun']['one'], se, fmt='o', color=C['hw'], mec='white', mew=0.3, lw=0.7, label='ibm_kingston')
        ax.plot(t, a['readout_model']['one'], '_', color='#222222', ms=8, mew=1.0, label=r'fit: error on qubit 74'); ax.set_ylim(-0.012, 0.022)
    ax.set_xticks(t); ax.set_xlabel(r'measurement $t$'); ax.set_ylabel(r'$\langle s_t\rangle$', labelpad=0)
    ax.legend(fontsize=5.4, loc='lower right' if rc else 'upper left', handletextpad=0.1, borderaxespad=0.15, labelspacing=0.15)
    ax.text(0.04, 0.9, '(a)', transform=ax.transAxes) if rc else ax.text(0.97, 0.04, '(a)', transform=ax.transAxes, ha='right')
    ax = axs[1]; tp = np.array(a['ideal_0.05']['three']); se = 1/np.sqrt(a['zz']['shots'])
    ax.plot([-0.06, 0.06], [-0.06, 0.06], '-', color=C['theory'], lw=0.5)
    ax.plot(tp, a['main']['three'], '.', color=C['grey'], ms=3, label=r'as compiled')
    ax.plot(tp, a['zz']['three'], 'o', color=C['SYK4'], mec='white', mew=0.2, ms=3, label=r'added $ZZ$, $\varphi=0.05$')
    ax.set_xlabel(r'predicted, $\varphi=0.05$'); ax.set_ylabel('three-point correlator', labelpad=0); lim = 1.15*max(abs(tp).max(), abs(np.array(a['zz']['three'])).max())
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.legend(fontsize=5.6, loc='upper left', handletextpad=0.1, borderaxespad=0.1); ax.text(0.97, 0.04, '(b)', transform=ax.transAxes, ha='right')
    fig.savefig(os.path.join(FIG, 'fig5_symmetry_hw.pdf'), bbox_inches='tight'); plt.close(fig)
    summary['hw_A'] = dict(readout=a['readout_model']['e'], chi2_one=(a['readout_model']['chi2_one_null'], a['readout_model']['chi2_one']), chi2_three=(a['readout_model']['chi2_three_null'], a['readout_model']['chi2_three']), zz=a['zz_fit'])
# ---------------------------------------------------------------- Fig. 6: record benchmark on hardware
def fig6():
    rows = json.load(open(os.path.join(DR, 'hw_C_visits.json'))); fig, ax = plt.subplots(figsize=(3.4, 2.1))
    sty = {12: ('#7fd0d0', 'o'), 24: ('#2aa3a3', 's'), 48: ('#0b5f5f', 'D')}; used = set(); tab = []
    for r in rows:
        if (r['n'], r['T']) not in [(12, 48), (24, 72), (48, 96)]: continue
        col, mkk = sty[r['n']]; v = r['visits']; dx = 0.06 if r['file'].endswith('908.json') else 0
        ax.errorbar(np.array([x['visit'] for x in v])+dx, [x['fid'] for x in v], [x['fid_se'] for x in v], fmt=mkk+'-', color=col, mec='white', mew=0.3, lw=0.8,
                    label=(r'$n=%d$, %d CZ' % (r['n'], r['cz'])) if r['n'] not in used else None); used.add(r['n'])
    for r in rows: tab.append((r['file'], r['n'], r['T'], r['cz'], round(r['fid'], 3), round(r['z'], 1), [(x['visit'], round(x['fid'], 3), round(x['fid_se'], 3), round(x['modelV'], 2)) for x in r['visits']]))
    summary['hw_C'] = tab
    ax.axhline(1, color=C['theory'], lw=0.5, ls=':');
    ax.set_ylim(0.4, 1.02); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel(r'visit (number of times each qubit has been measured)'); ax.set_ylabel(r'record fidelity $\mathcal{F}$')
    h, l = ax.get_legend_handles_labels(); o = np.argsort([int(re.search(r'n=(\d+)', x).group(1)) for x in l]); ax.legend([h[i] for i in o], [l[i] for i in o], fontsize=6.3, loc='upper right', bbox_to_anchor=(1.0, 0.9), handletextpad=0.3, labelspacing=0.2)
    fig.savefig(os.path.join(FIG, 'fig6_benchmark_hw.pdf'), bbox_inches='tight'); plt.close(fig)
for f in (fig1, fig2, fig4, fig5, fig6, fig7):
    try: f(); print('ok', f.__name__)
    except Exception as e:
        import traceback; traceback.print_exc(); print('FAILED', f.__name__)
json.dump(summary, open(os.path.join(DR, 'figure_numbers.json'), 'w'), indent=1)
