# Builds Fig. 3 (approach to the law at short times) from data/prxq. Run from anywhere: python paper/make_fig3.py
# (Carried over from the previous version of the package; only fig3 is used in this paper.)
import os, re, json, collections, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.special import digamma as psi
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.environ.get('RECORD_DATA', os.path.join(HERE, '..', 'data', 'prxq')); FIG = os.path.join(HERE, 'figs')
os.makedirs(FIG, exist_ok=True)
jl = lambda name: [json.loads(l) for l in open(os.path.join(DATA, name)) if l.strip().startswith('{')]
Im = lambda m: 1-(psi(m+1)-psi(m/2+1))/np.log(2)
# one colour and one marker per entity, the same in every figure
C = dict(GUE='#257de0', SYK4='#f47230', SYK6='#00b894', free='#c98a00', haar='#6a4ce2', theory='#222222', rand='#777777')
MK = dict(GUE='o', SYK4='s', SYK6='^', free='D', haar='v')
plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.frameon': False,
                     'font.family': 'serif', 'mathtext.fontset': 'cm', 'lines.markersize': 4, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42})
def ms(v): v = np.asarray(v, float); return v.mean(), (v.std()/np.sqrt(len(v)) if len(v) > 1 else 0.0)

# ---------------------------------------------------------------- Fig. 1: protocol and symmetry
def fig1():
    fig = plt.figure(figsize=(3.4, 4.3)); gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.25], width_ratios=[1.6, 1], hspace=0.38, wspace=0.6)
    ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 10); ax.set_ylim(-1.5, 4.2); ax.axis('off')
    for q in range(4): ax.plot([0.2, 9.8], [q, q], color='#555555', lw=0.6, zorder=0)
    for t in range(4):
        x0 = 0.6+2.3*t
        ax.add_patch(FancyBboxPatch((x0, -0.3), 1.0, 3.6, boxstyle='round,pad=0.02,rounding_size=0.12', fc='#dbe9fb', ec='#257de0', lw=0.7))
        ax.text(x0+0.5, 1.5, r'$U_{%d}$' % (t+1), ha='center', va='center', fontsize=8)
        q = 3-t; xm = x0+1.55
        ax.add_patch(FancyBboxPatch((xm-0.28, q-0.28), 0.56, 0.56, boxstyle='round,pad=0.02,rounding_size=0.08', fc='white', ec='#222222', lw=0.7))
        ax.text(xm, q, r'$Z$', ha='center', va='center', fontsize=6.5)
        ax.plot([xm, xm], [q-0.3, -0.75], color='#222222', lw=0.5, ls=':')
        ax.text(xm, -1.15, r'$s_{%d}$' % (t+1), ha='center', va='center', fontsize=8)
    ax.text(9.9, -1.15, r'$\cdots$', ha='center', va='center'); ax.text(-0.15, 4.0, '(a)', fontsize=8, va='top')
    rows = collections.defaultdict(list)
    for l in open(os.path.join(DATA, 'out_r13_selection_noise.txt')):
        p = l.split()
        if p and p[0] in ('match', 'ferm4', 'haar') and len(p) == 9: rows[p[0]].append([float(v) for v in p[2:]])
    zz = {float(m.group(1)): float(m.group(2)) for m in re.finditer(r'phi = ([\d.]+)\s+A = ([\d.e+-]+)', open(os.path.join(DATA, 'out_r13_selection_noise.txt')).read())}
    gam = {float(m.group(1)): float(m.group(2)) for m in re.finditer(r'gamma = ([\d.]+)\s+A = ([\d.e+-]+)', open(os.path.join(DATA, 'out_r13_selection_noise.txt')).read())}
    ax = fig.add_subplot(gs[1, 0]); cols = [0, 1, 2, 3, 5]; labels = ['no noise', 'depolarizing', 'readout, sym.', 'amp. damping', 'readout, asym.']
    fam = [('match', 'matchgate', C['free'], 'D'), ('ferm4', r'with $ZZ$', C['SYK4'], 's'), ('haar', 'Haar', C['haar'], 'v')]
    for k, (f, lab, col, mk) in enumerate(fam):
        for j, c in enumerate(cols):
            y = np.clip([r[c] for r in rows[f]], 1e-16, None)
            ax.plot(np.full(len(y), j)+0.18*(k-1), y, mk, color=col, mec='white', mew=0.3, label=lab if j == 0 else None)
    ax.set_yscale('log'); ax.set_ylim(1e-17, 3); ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1]); ax.set_xticks(range(len(cols))); ax.set_xticklabels(labels, rotation=38, ha='right', fontsize=6.5)
    ax.set_ylabel(r'asymmetry $A$'); ax.legend(loc='center left', bbox_to_anchor=(0.0, 0.52), fontsize=6.5, handletextpad=0.2); ax.text(-0.34, 1.02, '(b)', transform=ax.transAxes, fontsize=8)
    ax = fig.add_subplot(gs[1, 1])
    g = sorted(gam); ax.plot(g, [gam[x] for x in g], 'D-', color=C['free'], lw=0.9, label=r'damping $\gamma$')
    z = sorted(zz); ax.plot(z, [zz[x] for x in z], 'o--', color=C['SYK4'], lw=0.9, mfc='white', label=r'$ZZ$ angle $\varphi$')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'error per layer or gate'); ax.set_ylabel(r'$A$', labelpad=1); ax.legend(fontsize=6.5, loc='upper left', handletextpad=0.3, borderpad=0.1)
    ax.set_ylim(2e-3, 1.5); ax.text(-0.42, 1.02, '(c)', transform=ax.transAxes, fontsize=8)
    fig.savefig(os.path.join(FIG, 'fig1_symmetry.pdf'), bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Fig. 2: the law
def law_data():
    d = collections.defaultdict(list)          # (model, m) -> list of (V, I)
    for r in jl('out_r9_law_dt2.jsonl'):
        if r['N'] >= 12: d[(r['model'], r['m'])].append((r['V'], r['I']))
    for f in ['r5_dt1_largeN.jsonl', 'r1_dt.jsonl']:
        for r in jl(f):
            if r['dt'] == 2.0 and r['model'] in ('GUE', 'SYK4') and r['eta'] == 1 and r['eps'] == 0:
                D = 2**(r['N']//2); V = r['V_over_eta2pred']*2/(D+2); d[(r['model'], D//2)].append((V, r['I2ln2_over_V']*V/(2*np.log(2))))
    for r in jl('out_r9_law_dt2_free.jsonl'): d[('free', r['m'])].append((r['V'], r['I']))
    return d
def fig2():
    d = law_data(); fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1], wspace=0.33))
    mm = np.geomspace(2, 1400, 200); ax = axs[0]; ax.plot(mm, Im(mm), '-', color=C['theory'], lw=0.8, label=r'exact $I(m)$', zorder=1)
    rnd = jl('out_r7_designs.jsonl'); kinds = dict(sector=(lambda r: 2**(int(r['N'])//2-1), 'o', r'random, parity sector'), nosym=(lambda r: 2**int(r['n']), 's', r'random, no symmetry'),
                                                    free=(lambda r: int(r['N'])-2, 'D', r'random, free fermions'))
    for k, (mf, mk, lab) in kinds.items():
        rr = [r for r in rnd if r['kind'] == k]; m = np.array([mf(r) for r in rr]); I = np.array([r['I'] for r in rr])
        for a in (axs[0], axs[1]):
            a.plot(m, I if a is axs[0] else I/Im(m), mk, mfc='none', mec=C['rand'], mew=0.7, ms=5.5, label=lab if a is axs[0] else None, zorder=2)
    for model, lab in [('GUE', 'GUE'), ('SYK4', r'SYK$_4$'), ('SYK6', r'SYK$_6$'), ('free', r'SYK$_2$')]:
        ks = sorted(k for k in d if k[0] == model); m = np.array([k[1] for k in ks]); I = [ms([x[1] for x in d[k]]) for k in ks]
        axs[0].plot(m, [i[0] for i in I], MK[model], color=C[model], mec='white', mew=0.3, label=lab, zorder=3)
        axs[1].errorbar(m, [i[0]/Im(k) for i, k in zip(I, m)], [i[1]/Im(k) for i, k in zip(I, m)], fmt=MK[model], color=C[model], mec='white', mew=0.3, lw=0.6, zorder=3)
    for fam, lab, col, mk in [('haar', 'brickwork, Haar', C['haar'], 'v'), ('match', 'brickwork, matchgate', C['free'], 'P')]:
        rr = [r for r in jl('out_r14_law.jsonl') if r['fam'] == fam]; m = np.array([2**r['n'] if fam == 'haar' else 2*r['n']-2 for r in rr]); I = np.array([r['device_I'] for r in rr])
        axs[0].plot(m, I, mk, color=col, mec='#222222', mew=0.4, label=lab, zorder=4)
        axs[1].errorbar(m, I/Im(m), [r['se_I']/Im(k) for r, k in zip(rr, m)], fmt=mk, color=col, mec='#222222', mew=0.4, lw=0.6, zorder=4)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'reach parameter $m$'); ax.set_ylabel(r'predictable information $I$ (bits)')
    h, l = ax.get_legend_handles_labels(); fig.legend(h, l, fontsize=6.3, loc='lower center', bbox_to_anchor=(0.5, 0.93), ncol=5, handletextpad=0.2, columnspacing=1.2)
    ax.text(0.93, 0.93, '(a)', transform=ax.transAxes, ha='right', va='top')
    ax = axs[1]; ax.axhline(1, color=C['theory'], lw=0.8, zorder=1); ax.set_xscale('log'); ax.set_ylim(0.9, 1.1); ax.set_xlabel(r'reach parameter $m$'); ax.set_ylabel(r'$I/I(m)$')
    ax.text(0.93, 0.93, '(b)', transform=ax.transAxes, ha='right', va='top')
    ax = axs[2]; q = collections.defaultdict(list)
    for f in ['r5_dt1_largeN.jsonl', 'r1_dt.jsonl']:
        for r in jl(f):
            if r['dt'] >= 1.0 and r['model'] in ('GUE', 'SYK4') and r['eta'] == 1 and r['eps'] == 0: q[(r['model'], 2**(r['N']//2-1))].append(r['I2ln2_over_V'])
    for (model, m), v in law_data().items():
        if model in ('GUE', 'SYK4', 'SYK6'): q[(model, m)] += [2*np.log(2)*x[1]/x[0] for x in v]
    mm = np.geomspace(24, 1400, 100); ax.plot(mm, 2*np.log(2)*(mm+1)*Im(mm)-1, '-', color=C['theory'], lw=0.8, label='Beta law')
    for model, lab in [('GUE', 'GUE'), ('SYK4', r'SYK$_4$'), ('SYK6', r'SYK$_6$')]:
        ks = sorted(k for k in q if k[0] == model); ax.plot([k[1] for k in ks], [np.mean(q[k])-1 for k in ks], MK[model], color=C[model], mec='white', mew=0.3, label=lab)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$m=D/2$'); ax.set_ylabel(r'$2\ln 2\,I/V-1$'); ax.legend(fontsize=6, loc='lower left'); ax.text(0.93, 0.93, '(c)', transform=ax.transAxes, ha='right', va='top')
    fig.savefig(os.path.join(FIG, 'fig2_law.pdf'), bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Fig. 3: finite dt
def fig3():
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.0), gridspec_kw=dict(wspace=0.42)); ax = axs[0]
    ex = collections.defaultdict(list); me = collections.defaultdict(list)
    for r in jl('out_r11_exact.jsonl'):
        if r['N'] == 16: ex[(r['model'], r['dt'])].append(r['V1_over_typ'])
    for r in jl('out_r11_measured.jsonl'):
        if r['N'] == 16: me[(r['model'], r['dt'])].append(r['V_over_eta2pred'])
    for model, lab in [('GUE', 'GUE'), ('SYK4', r'SYK$_4$')]:
        t = sorted(k[1] for k in ex if k[0] == model); ax.plot(t, [np.mean(ex[(model, x)]) for x in t], '-', color=C[model], lw=0.9)
        t = sorted(k[1] for k in me if k[0] == model); ax.plot(t, [np.mean(me[(model, x)]) for x in t], MK[model], color=C[model], mec='white', mew=0.3, label=lab)
    ax.axhline(1, color=C['theory'], lw=0.5, ls=':'); ax.axhline(2, color=C['rand'], lw=0.5, ls='--'); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.08, 3.6); ax.set_ylim(0.8, 60)
    ax.set_xlabel(r'time step $dt$'); ax.set_ylabel(r'$V/V_{\rm typ}$', labelpad=1); ax.legend(fontsize=6.5, loc='upper right'); ax.text(0.93, 0.62, '(a)', transform=ax.transAxes, ha='right')
    ax.text(3.3, 2.25, 'one-step limit', fontsize=5.5, color=C['rand'], ha='right')
    ax = axs[1]; st = collections.defaultdict(list); one = collections.defaultdict(list)
    for f in ['r1_dt.jsonl', 'r5_dt1_largeN.jsonl']:
        for r in jl(f):
            if r['dt'] == 0.5 and r['eta'] == 1 and r['eps'] == 0 and r['model'] in ('GUE', 'SYK4'): st[(r['model'], r['N'])].append(r['V_over_eta2pred'])
    for r in jl('out_r6_otoc.jsonl'):
        if r['dt'] == 0.5: one[(r['model'], r['N'])].append(r['V1_over_typ'])
    two = {(r['model'], r['N']): r['Vk'][2] for r in jl('out_r11_kstep.jsonl')}
    for model, lab in [('GUE', 'GUE'), ('SYK4', r'SYK$_4$')]:
        Ns = sorted(k[1] for k in st if k[0] == model)
        ax.plot(Ns, [np.mean(st[(model, n)]) for n in Ns], MK[model], color=C[model], mec='white', mew=0.3, ms=5, label='simulation' if model == 'GUE' else None)
        ax.plot(Ns, [np.mean(one[(model, n)]) for n in Ns], MK[model]+'-', color=C[model], mfc='white', mew=0.7, lw=0.7, ms=3.5, label='one step' if model == 'GUE' else None)
        ax.plot(Ns, [two[(model, n)] for n in Ns], 'x', color=C[model], mew=0.9, ms=4.5, label='two steps' if model == 'GUE' else None)
    ax.set_xlabel(r'$N$'); ax.set_ylabel(r'$V/V_{\rm typ}$ at $dt=0.5$', labelpad=1); ax.set_xticks([12, 14, 16, 18, 20]); ax.set_ylim(1.0, 1.62); ax.set_xlim(11.4, 20.6); ax.legend(fontsize=6, loc='upper left', handletextpad=0.2, labelspacing=0.2)
    ax.text(20.3, 1.29, r'SYK$_4$', fontsize=6.5, color=C['SYK4'], ha='right'); ax.text(20.3, 1.12, 'GUE', fontsize=6.5, color=C['GUE'], ha='right'); ax.text(0.93, 0.9, '(b)', transform=ax.transAxes, ha='right')
    fig.savefig(os.path.join(FIG, 'fig3_dt.pdf'), bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Fig. 4: two-point share
def fig4():
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for name, lab, mk, mfc in [('out_syk2.txt', r'SYK$_2$', 'D', C['free']), ('out_haar.txt', r'Haar $SO(N)$ steps', 'D', 'white')]:
        N, sh = [], []
        for l in open(os.path.join(DATA, name)):
            m = re.search(r'N=\s*(\d+).*R2/V=([\d.]+)%', l)
            if m: N.append(int(m.group(1))); sh.append(float(m.group(2))/100)
        ax.plot(N, sh, mk, color=C['free'], mfc=mfc, mew=0.7, label=lab)
    NN = np.geomspace(8, 100, 100); ax.plot(NN, (NN-1)/(2*(NN-2)), '-', color=C['free'], lw=0.8)
    conv = lambda S, N: S*2*(2**(N//2)+2)/2**N                      # (D^2/4) sum c^2  ->  share = sum c^2 / V_typ
    pts = collections.defaultdict(dict)
    sh = collections.defaultdict(list)
    for r in jl('out_r12_share_dt2_many.jsonl'): sh[(r['model'], r['N'])].append(r['sumc2_times_D2over4'])
    for (model, N), v in sh.items():
        if model == 'SYK6' or (model == 'SYK4' and N == 16): pts[model][N] = ms(v)
    for r in jl('out_r17_sumrule_check.jsonl'):
        pts[{'gue': 'GUE', 'syk4': 'SYK4', 'fresh': 'fresh'}[r['kind']]][r['N']] = (r['mean'], r['se'])
    for model, lab, col, mk, mfc, dx in [('fresh', 'fresh Haar steps', C['rand'], 'o', 'white', 0.97), ('GUE', 'GUE', C['GUE'], MK['GUE'], C['GUE'], 0.99), ('SYK4', r'SYK$_4$', C['SYK4'], MK['SYK4'], C['SYK4'], 1.01), ('SYK6', r'SYK$_6$', C['SYK6'], MK['SYK6'], C['SYK6'], 1.03)]:
        Ns = sorted(pts[model]); ax.errorbar(np.array(Ns)*dx, [conv(pts[model][n][0], n) for n in Ns], [conv(pts[model][n][1], n) for n in Ns], fmt=mk, color=col, mfc=mfc, mec=col if mfc == 'white' else 'white', mew=0.6 if mfc == 'white' else 0.3, lw=0.6, label=lab)
    NN = np.linspace(11, 17, 50); D = 2**(NN/2); ax.plot(NN, 2*(D+2)/D**2, '-', color=C['theory'], lw=0.8); ax.plot(NN, 4*(D+2)/D**2, '--', color=C['SYK6'], lw=0.8)
    ax.text(17.3, 2*(258)/256**2*0.75, r'$2/D$', fontsize=7); ax.text(17.3, 4*(258)/256**2*1.15, r'$4/D$', fontsize=7, color='#007a62'); ax.text(40, 0.62, r'$\frac{N-1}{2(N-2)}$', fontsize=8)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xticks([8, 12, 16, 24, 32, 48, 64, 96]); ax.set_xticklabels(['8', '12', '16', '24', '32', '48', '64', '96']); ax.minorticks_off()
    ax.set_xlabel(r'number of Majorana modes $N$'); ax.set_ylabel('two-point share of $I$'); ax.set_ylim(4e-3, 1.6); ax.legend(fontsize=6.5, loc='center right', handletextpad=0.2)
    fig.savefig(os.path.join(FIG, 'fig4_share.pdf'), bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Fig. 5: cost
def fig5():
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.0), gridspec_kw=dict(wspace=0.42)); ax = axs[0]; rr = jl('out_r14_noise.jsonl')
    for fam, lab, col, mk in [('match', 'matchgate', C['free'], 'D'), ('haar', 'Haar', C['haar'], 'v')]:
        a = sorted([r for r in rr if r['fam'] == fam and r['eps'] == 0], key=lambda r: r['p2'])
        ax.errorbar([100*r['p2'] for r in a], [r['Vhat_over_law'] for r in a], [r['se'] for r in a], fmt=mk+'-', color=col, mec='white', mew=0.3, lw=0.8, label=r'$\hat V$, '+lab)
    dm = sorted([r for r in jl('out_r15_device_dm_match6.jsonl') if r['eps'] == 0], key=lambda r: r['p2'])
    ax.errorbar([100*r['p2'] for r in dm], [r['Vdev'] for r in dm], [r['se_Vdev'] for r in dm], fmt='D--', color=C['free'], mfc='white', mew=0.7, lw=0.8, label=r'$V_{\rm dev}$, matchgate')
    try:
        dh = sorted([r for r in jl('out_r15_device_dm_haar6.jsonl') if r['eps'] == 0], key=lambda r: r['p2'])
        if dh: ax.errorbar([100*r['p2'] for r in dh], [r['Vdev'] for r in dh], [r['se_Vdev'] for r in dh], fmt='v--', color=C['haar'], mfc='white', mew=0.7, lw=0.8, label=r'$V_{\rm dev}$, Haar')
    except FileNotFoundError: pass
    ax.set_xlabel(r'gate error $p_2$ (%)'); ax.set_ylabel('relative to the law', labelpad=1); ax.set_ylim(0, 1.12); ax.legend(fontsize=5.8, loc='upper right', handletextpad=0.2, labelspacing=0.2); ax.text(0.06, 0.06, '(a)', transform=ax.transAxes)
    ax = axs[1]; N = [8, 10, 12, 14]
    pred = dict(SYK4=[77.5, 61.6, 43.2, 24.7], free=[84.9, 77.4, 75.2, 63.8]); meas = dict(SYK4=[77.5, 61.3, 42.5, 25.2], free=[85.3, 77.0, 75.6, 65.4])   # data/prxq/out_r2_learning_cost.txt; notes/origin/13
    for model, lab in [('free', r'SYK$_2$'), ('SYK4', r'SYK$_4$')]:
        ax.plot(N, pred[model], '-', color=C[model], lw=0.9); ax.plot(N, meas[model], MK[model], color=C[model], mec='white', mew=0.3, label=lab)
    ax.set_xlabel(r'$N$'); ax.set_ylabel('captured fraction (%)', labelpad=1); ax.set_xticks(N); ax.set_ylim(0, 100); ax.legend(fontsize=6.5, loc='lower left'); ax.text(0.93, 0.9, '(b)', transform=ax.transAxes, ha='right')
    fig.savefig(os.path.join(FIG, 'fig5_cost.pdf'), bbox_inches='tight'); plt.close(fig)

def fig6():
    fig, ax = plt.subplots(figsize=(3.4, 2.3)); rr = jl('out_r16_matchgate_depth.jsonl'); ramp = {4: '#84b9f3', 8: '#338ced', 16: '#1b64be', 32: '#0e3d7e'}; mks = {4: 'o', 8: 's', 16: '^', 32: 'D'}
    for n in sorted(ramp):
        a = sorted([r for r in rr if r['n'] == n], key=lambda r: r['L'])
        if not a: continue
        ax.errorbar([r['L'] for r in a], [r['eps'] for r in a], [r['se'] for r in a], fmt=mks[n]+'-', color=ramp[n], mec='white', mew=0.3, lw=0.8, label=r'$n=%d$' % n)
        ax.plot([r['L'] for r in a], [r['one_step_eps'] for r in a], ':', color=ramp[n], lw=0.8)
    ax.axhline(0, color=C['theory'], lw=0.5); ax.axhspan(-0.01, 0.01, color='#dddddd', lw=0, zorder=0)
    ax.set_xscale('log', base=2); ax.set_yscale('symlog', linthresh=0.02, linscale=0.6); ax.set_ylim(-0.03, 3); ax.set_yticks([-0.02, 0, 0.02, 0.1, 1]); ax.set_yticklabels(['$-0.02$', '0', '0.02', '0.1', '1'])
    ax.set_xlabel(r'brickwork periods between measurements, $L$'); ax.set_ylabel(r'design error $(N-1)V-1$'); ax.legend(fontsize=6.5, loc='upper right', title='qubits', title_fontsize=6.5)
    fig.savefig(os.path.join(FIG, 'fig6_depth.pdf'), bbox_inches='tight'); plt.close(fig)

if __name__ == '__main__':
    for f in (fig3,):
        try: f(); print('ok', f.__name__)
        except Exception as e: print('FAILED', f.__name__, repr(e))
