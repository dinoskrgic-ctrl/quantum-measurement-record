#!/usr/bin/env python3
# One entry point for checking the package.
#   python reproduce_all.py --quick    about 5 minutes on a laptop: independent brute-force checks plus small versions of every
#                                      central calculation, each compared with the value quoted in the paper (PASS / FAIL)
#   python reproduce_all.py --full     reruns the production scripts into repro_out/ (several hours on 2 cores) and rebuilds the
#                                      figures from that folder (paper/figs is overwritten; compare with the shipped PDFs)
# Needs numpy, scipy and (for the figures) matplotlib.
import os, sys, time, json, subprocess, importlib
ROOT = os.path.dirname(os.path.abspath(__file__)); PRXQ = os.path.join(ROOT, 'code', 'prxq'); CORE = os.path.join(ROOT, 'code', 'core')
sys.path[:0] = [PRXQ, CORE]; os.environ.setdefault('OMP_NUM_THREADS', '1')
results = []
def check(name, fn):
    t0 = time.time()
    try: ok, detail = fn()
    except Exception as e: ok, detail = False, 'error: %r' % (e,)
    results.append(ok); print('%s | %-58s | %s | %.0f s' % ('PASS' if ok else 'FAIL', name, detail, time.time()-t0), flush=True)
def sh(args, cwd=None): return subprocess.run([sys.executable]+args, cwd=cwd or ROOT, capture_output=True, text=True).stdout

def quick():
    import numpy as np
    check('independent brute-force checks (code/checks)', lambda: (lambda o: ('ALL PASS' in o, o.strip().splitlines()[-1]))(sh([os.path.join('code', 'checks', 'independent_checks.py')])))
    def theta():
        o = sh([os.path.join(PRXQ, 'r3_theta_antiunitary.py')]); return (o.count('|Theta H Theta^-1 + H| = 0.0e+00') == 6 and 'Theta Gamma Theta^-1 = -Gamma (pred -)' in o, 'Theta H Theta^-1 = -H for q = 2, 6 at N = 8, 10, 12; Gamma flips at N = 10')
    check('antiunitary: q mod 4 rule and parity twist', theta)
    r7 = importlib.import_module('r7_designs_beta')
    def laws():
        a = r7.chaotic(8, T=12, nseq=3000); b = r7.free(16, T=24, nseq=600); c = r7.nosym(3, T=12, nseq=3000)
        ok = abs(a['V_over_pred']-1) < 0.04 and abs(a['I']/a['I_exact']-1) < 0.04 and abs(b['V_times_Nm1']-1) < 0.05 and abs(c['V_over_pred']-1) < 0.04
        return ok, 'V(m+1) = %.3f (sector), %.3f (no symmetry), %.3f (free); I/I(m) = %.3f' % (a['V_over_pred'], c['V_over_pred'], b['V_times_Nm1'], a['I']/a['I_exact'])
    check('random-circuit theorem and Beta law', laws)
    r1 = importlib.import_module('r1_robust'); r6 = importlib.import_module('r6_otoc_dt')
    def ham():
        v = np.mean([r1.run(12, m, s, dt=2.0, T=500, nseq=200)['V_over_eta2pred'] for m in ('SYK4', 'GUE') for s in (1, 2)]); return abs(v-1) < 0.06, 'V/V_typ = %.3f at dt = 2, N = 12 (SYK4, GUE)' % v
    check('fixed Hamiltonians on the law at long dt', ham)
    def otoc():
        a = r6.analyse(12, 'SYK4', 1, 0.5); m = r1.run(12, 'SYK4', 1, dt=0.5, T=500, nseq=200)['V_over_eta2pred']
        return abs(a['V1_over_typ']-1.21) < 0.03 and abs(m-a['V1_over_typ']) < 0.08, 'one-step %.3f (paper 1.21), simulation %.3f, F = %.2f' % (a['V1_over_typ'], m, a['F'])
    check('finite dt: one-step OTOC formula, SYK4, N = 12', otoc)
    r10 = importlib.import_module('r10_free_dt'); gauss = importlib.import_module('gauss'); r9 = importlib.import_module('r9_law_dt2')
    def freedt():
        o = np.mean([r10.one_step(gauss.R_of(32, s, 0.25))*31 for s in (1, 2, 3)]); m = np.mean([r9.free(32, s, dt=0.25, nseq=200, T=200)['V']*31 for s in (1, 2, 3)])
        return abs(o-1.05) < 0.02 and abs(m-o) < 0.08, 'N = 32, dt = 0.25: one-step %.3f (paper 1.05), simulation %.3f' % (o, m)
    check('finite dt: free-fermion one-step formula', freedt)
    r8 = importlib.import_module('r8_product_start')
    def prod():
        a = r8.asym(8, 2, times=(0, 80)); b = r8.asym(8, 4, times=(80,)); return a[80] < 1e-10 and a[0] > 0.5 and b[80] > 0.1, 'N = 8: q = 2 asymmetry %.1e -> %.1e after 80 steps; q = 4 stays %.2f' % (a[0], a[80], b[80])
    check('selection rule from a product start', prod)
    def sym():
        o = sh([os.path.join(PRXQ, 'r13_selection_noise.py'), 'quick']); row = [float(x) for x in [l for l in o.splitlines() if l.startswith('match 1')][0].split()[2:]]
        zz = float([l for l in o.splitlines() if 'phi = 0.05' in l][0].split('A/phi =')[1])
        return max(row[0], row[1], row[2], row[6]) < 1e-12 and 0.03 < row[3] < 0.08 and 1.1 < zz < 1.5, 'matchgate A: %.0e ideal, %.0e depolarising, %.3f damping; ZZ slope %.2f' % (row[0], row[1], row[3], zz)
    check('symmetry under noise (exact, 4 qubits)', sym)
    r12 = importlib.import_module('r12_share_dt2')
    def share():
        s4 = np.mean([r12.share(10, 'SYK4', s)['sumc2_times_D2over4'] for s in range(1, 41)]); s6 = np.mean([r12.share(10, 'SYK6', s)['sumc2_times_D2over4'] for s in range(1, 41)])
        return s6/s4 > 1.4, 'N = 10, 40 draws: (D^2/4) sum c^2 = %.2f (SYK4), %.2f (SYK6); ratio %.2f (prediction 2)' % (s4, s6, s6/s4)
    check('two-point sum rule and its doubling for SYK6', share)
    r17 = importlib.import_module('r17_sumrule_check')
    def fresh():
        v = [r17.S_of(10, 'fresh', 500+s) for s in range(60)]; m, e = np.mean(v), np.std(v)/np.sqrt(60); return abs(m-1) < 4*e+0.05, 'fresh Haar steps, N = 10: %.2f +- %.2f (prediction 1)' % (m, e)
    check('sum rule with fresh random steps', fresh)
    r16 = importlib.import_module('r16_matchgate_depth')
    def depth():
        a = r16.run(8, 1, S=400); b = r16.run(8, 16, S=600); return a['eps'] > 0.25 and abs(b['eps']) < 0.06, 'n = 8: (N-1)V - 1 = %.2f at 1 period, %.3f at 16 periods' % (a['eps'], b['eps'])
    check('local matchgate brickwork: depth needed', depth)
    r14 = importlib.import_module('r14_device_sim'); r15 = importlib.import_module('r15_device_dm')
    def noise():
        t = r14.experiment('match', 4, 4, 12, 3000, 0.003, 0.0); d = r15.experiment('match', 4, 4, 12, 2000, 0.003, 0.0)
        ok = abs(t['Vhat_over_law']-d['Vhat']) < 0.06 and d['Vdev'] < d['Vhat']-0.03 and d['Vdev'] > d['Vhat']**2/d['Vmod']-0.04
        return ok, 'p2 = 0.3%%: V_hat = %.2f (trajectories), %.2f (density matrix); device V_dev = %.2f, Cauchy-Schwarz lower bound %.2f (saturated within sampling error at weak noise)' % (t['Vhat_over_law'], d['Vhat'], d['Vdev'], d['Vhat']**2/d['Vmod'])
    check('noisy device: estimator vs true predictability', noise)
    print('\n%d of %d checks passed' % (sum(results), len(results)))

FULL = [  # (script, arguments, output file or None for stdout capture)
    ('r3_theta_antiunitary.py', [], 'out_r3_theta.txt'), ('r7_designs_beta.py', ['{o}/out_r7_designs.jsonl'], None), ('r8_product_start.py', [], 'out_r8_product_start.txt'),
    ('r1_robust.py', ['dt'], None), ('r1_robust.py', ['weak'], None), ('r5_dt1_largeN.py', [], None),
    ('r6_otoc_dt.py', ['otoc'], 'out_r6_otoc.jsonl'), ('r9_law_dt2.py', ['syk6', '{o}/out_r9_law_dt2.jsonl'], None), ('r9_law_dt2.py', ['main', '{o}/out_r9_law_dt2.jsonl'], None),
    ('r9_law_dt2.py', ['free', '{o}/out_r9_law_dt2_free.jsonl'], None), ('r10_free_dt.py', ['{o}/out_r10_free_dt.jsonl'], None),
    ('r11_fine_dt.py', ['exact', '{o}/out_r11_exact.jsonl'], None), ('r11_fine_dt.py', ['measured', '{o}/out_r11_measured.jsonl'], None), ('r11_fine_dt.py', ['kstep', '{o}/out_r11_kstep.jsonl'], None),
    ('r12_share_dt2.py', ['{o}/out_r12_share_dt2_many.jsonl', 'many'], None), ('r17_sumrule_check.py', ['{o}/out_r17_sumrule_check.jsonl'], None),
    ('r13_selection_noise.py', [], 'out_r13_selection_noise.txt'), ('r14_device_sim.py', ['law', '{o}/out_r14_law.jsonl'], None), ('r14_device_sim.py', ['noise', '{o}/out_r14_noise.jsonl'], None),
    ('r15_device_dm.py', ['n4', '{o}/out_r15_device_dm.jsonl'], None), ('r15_device_dm.py', ['match6', '{o}/out_r15_device_dm_match6.jsonl'], None),
    ('r16_matchgate_depth.py', ['{o}/out_r16_matchgate_depth.jsonl'], None), ('g2_twopoint_share.py', ['syk2'], 'out_syk2.txt'), ('g2_twopoint_share.py', ['haar'], 'out_haar.txt'),
]
def full():
    out = os.path.join(ROOT, 'repro_out'); os.makedirs(out, exist_ok=True)
    for script, args, capture in FULL:
        t0 = time.time(); a = [x.format(o=out) for x in args]; p = subprocess.run([sys.executable, os.path.join(PRXQ, script)]+a, cwd=out, capture_output=True, text=True)
        if capture: open(os.path.join(out, capture), 'w').write(p.stdout)
        print('%-28s %-40s exit %d  %.0f s' % (script, ' '.join(args)[:40], p.returncode, time.time()-t0), flush=True)
    for f in ['out_depth.txt']:   # inputs of the figures that this script does not regenerate (see REPRODUCE.md)
        src = os.path.join(ROOT, 'data', 'prxq', f)
        if os.path.exists(src) and not os.path.exists(os.path.join(out, f)): open(os.path.join(out, f), 'w').write(open(src).read())
    env = dict(os.environ, RECORD_DATA=out); print(subprocess.run([sys.executable, os.path.join(ROOT, 'paper', 'make_figures.py')], env=env, capture_output=True, text=True).stdout)
if __name__ == '__main__':
    if '--full' in sys.argv: full()
    elif '--quick' in sys.argv: quick()
    else: print(__doc__ or 'usage: python reproduce_all.py --quick | --full')
