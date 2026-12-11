#!/usr/bin/env python
"""Edge model for the slow circuits of the open brickwork chain.

The one-step excess of a fixed circuit is F + D <c_1^2> (Eq. (onestep) of the paper, see onestep.py), and in the slow
circuits c_1 is carried by the pair of qubits at one end of the chain. Here that correlator is computed from the
gates near the end alone: operators supported on the first R sites are evolved in the Heisenberg picture, and
whatever the gate on the bond (R-1, R) moves to site R is dropped. Nothing of size 2^n is built, so the correlator
is available at any depth and without the 1/D floor of a finite chain. The result is the truncated model's, not an
exact one: `check` compares it with the exact correlator of the full chain.

  python contrib/edge_mode.py check                          # against exact correlators at n = 10, R = 4, 6, 8
  python contrib/edge_mode.py compare [--R 8]                # against data/onestep_scan_haar.jsonl, circuit by circuit
  python contrib/edge_mode.py seeds N S0 S1 [--R 8]          # edge model for the circuits floquet('haar', N, seed), seed = S0..S1
  python contrib/edge_mode.py ensemble [--ends 2000] [--R 8] # independent random ends: decay factors, fractions of slow circuits at any n
  python contrib/edge_mode.py table                          # prints the stored results
  python contrib/edge_mode.py figure                         # figs/fig_slow_fraction.pdf
"""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import svsim
DATA = os.path.join(HERE, 'data'); ENS = os.path.join(DATA, 'edge_ensemble.npz'); CMP = os.path.join(DATA, 'edge_compare.jsonl')
SUM = os.path.join(DATA, 'edge_summary.json')

S = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1.])]
P2 = np.array([np.kron(a, b) for a in S for b in S])                    # P2[4*a1 + a2] = sigma_a1 (x) sigma_a2
SWAP = np.eye(4)[[0, 2, 1, 3]]

def ptm(U):
    """G[a, b] = Tr[P_a U^+ P_b U]/4: the map B -> U^+ B U on Pauli coefficients (real 16 x 16)."""
    V = np.einsum('aij,jk->aik', P2, U); W = np.einsum('ji,ajk->aik', U.conj(), V)          # W[b] = U^+ P_b U
    return np.einsum('aij,bji->ab', P2, W).real/4

def end_gates(gates, n, side):
    """Gates of one period as seen from an end: list of (i, U) with site 0 the end qubit, in circuit order."""
    if side == 'left': return [(i, U) for i, U in gates]
    return [(n - 2 - i, SWAP@U@SWAP) for i, U in gates]

def period(v, ops):
    """One Heisenberg step on v of shape (4,)*R + (...): ops are applied in the given order (last gate of the period first)."""
    for kind, i, G in ops:
        if kind == 2: v = np.moveaxis(np.tensordot(G, v, axes=([2, 3], [i, i+1])), [0, 1], [i, i+1])
        else: v = np.moveaxis(np.tensordot(G, v, axes=([1], [i])), 0, i)
    return v

def make_ops(egates, R):
    """Truncated Heisenberg step for the sites 0..R-1. A gate on (R-1, R) keeps only what stays on site R-1."""
    ops = []
    for i, U in reversed(egates):
        if i + 1 <= R - 1: ops.append((2, i, ptm(U).reshape(4, 4, 4, 4)))
        elif i == R - 1: ops.append((1, i, ptm(U).reshape(4, 4, 4, 4)[:, 0, :, 0].copy()))
    return ops

def correlators(egates, R, lmax, npair=3):
    """c[L-1, j] for L = 1..lmax and j = 0..npair-1: correlator of the pair of end sites (j, j+1). On the left end the
    later measurement is on site j+1 (Z_{j+1} is evolved, Z_j is read); on the right end, in mirrored sites, Z_j is
    evolved and Z_{j+1} read. Both are returned: array (lmax, npair, 2), last index 0 = 'evolve j+1, read j'."""
    ops = make_ops(egates, R); v = np.zeros((4,)*R + (2*npair,))
    def idx(site): t = [0]*R; t[site] = 3; return tuple(t)
    for j in range(npair): v[idx(j+1) + (2*j,)] = 1; v[idx(j) + (2*j+1,)] = 1
    out = np.empty((lmax, npair, 2))
    for L in range(lmax):
        v = period(v, ops)
        for j in range(npair): out[L, j, 0] = v[idx(j) + (2*j,)]; out[L, j, 1] = v[idx(j+1) + (2*j+1,)]
    return out

def leading(egates, R, k=3):
    """Largest eigenvalues (in modulus) of the truncated step on traceless operators."""
    from scipy.sparse.linalg import LinearOperator, eigs
    ops = make_ops(egates, R); N = 4**R
    def mv(x):
        v = np.array(x, float).reshape((4,)*R); v[(0,)*R] = 0; w = period(v, ops); w[(0,)*R] = 0; return w.reshape(-1)
    if R <= 3:
        M = np.array([mv(e) for e in np.eye(N)]).T; ev = np.linalg.eigvals(M)
    else:
        ev = eigs(LinearOperator((N, N), matvec=mv, dtype=float), k=k, which='LM', return_eigenvectors=False, tol=1e-9, maxiter=5000)
    return ev[np.argsort(-abs(ev))][:k]

def chain_excess(n, gates, R, depths, npair=3):
    """Edge-model D <c_1^2> of the open chain of n qubits at the given depths: (2^n/n) * sum of c^2 over the pairs near both ends."""
    lmax = max(depths); cl = correlators(end_gates(gates, n, 'left'), R, lmax, npair)[:, :, 0]; cr = correlators(end_gates(gates, n, 'right'), R, lmax, npair)[:, :, 1]
    s = (cl**2).sum(1) + (cr**2).sum(1)
    return {L: float(2.0**n/n*s[L-1]) for L in depths}, cl, cr

# ------------------------------------------------------------------ checks
def check():
    import onestep
    ok = True; n = 10
    print('exact correlator of the end pair in the full chain (n = %d, all basis states) against the edge model' % n)
    print(' seed  end     L    exact c        R = 4          R = 6          R = 8')
    for seed in (12, 132, 3):
        gates, n1 = svsim.haar_gates(n, seed); depths = [4, 8, 12, 16, 20]
        ex = onestep.consecutive_c(n, gates, depths, K=2**n, workers=4)
        for side in ('left', 'right'):
            eg = end_gates(gates, n, side); cs = {R: correlators(eg, R, max(depths), 1) for R in (4, 6, 8)}
            for L in depths:
                C = ex[L][2]; c = C[1, 0] if side == 'left' else C[n-1, n-2]
                m = [cs[R][L-1, 0, 0 if side == 'left' else 1] for R in (4, 6, 8)]
                print(' %3d  %-5s %3d  %+.3e   %+.3e   %+.3e   %+.3e' % (seed, side, L, c, m[0], m[1], m[2]))
                if abs(c) > 20.0/2**n and abs(m[2] - c) > 0.1*abs(c) + 2.0/2**n: ok = False
    print('PASS' if ok else 'FAIL', '(R = 8 within 10% + 2/D of the exact value wherever |c| > 20/D)')
    return ok

def jl(path): return [json.loads(l) for l in open(path)] if os.path.exists(path) else []

SEEDS = os.path.join(DATA, 'edge_seeds.jsonl')
def seeds(n, s0, s1, R, npair=3):
    """Edge model for the circuits floquet('haar', n, seed), seed = s0..s1: D<c_1^2> at L = 2n and 4n, split by end."""
    done = {(r['n'], r['seed'], r['R']) for r in jl(SEEDS)}; depths = [2*n, 4*n]
    for seed in range(s0, s1 + 1):
        if (n, seed, R) in done: continue
        gates, n1 = svsim.haar_gates(n, seed); ex, cl, cr = chain_excess(n, gates, R, depths, npair); f = 2.0**n/n
        rec = dict(n=n, seed=seed, R=R, npair=npair, edge={str(L): ex[L] for L in depths}, left={str(L): float(f*(cl[L-1]**2).sum()) for L in depths}, right={str(L): float(f*(cr[L-1]**2).sum()) for L in depths})
        with open(SEEDS, 'a') as fh: fh.write(json.dumps(rec) + '\n')

def seeds_table():
    rows = jl(SEEDS); res = {}
    if not rows: return res
    print('edge model for the circuits of the paper\'s ensemble (seeds as listed): fraction with D<c_1^2> above the threshold')
    print('   n  circuits | L = 2n: > 1%    > 2%    > 5%    > 20%   (left end alone > 2%, right end alone > 2%) | L = 4n: > 1%    > 2%    > 5%')
    for n in sorted({r['n'] for r in rows}):
        rs = [r for r in rows if r['n'] == n]; x2 = np.array([r['edge'][str(2*n)] for r in rs]); x4 = np.array([r['edge'][str(4*n)] for r in rs])
        l2 = np.array([r['left'][str(2*n)] for r in rs]); r2 = np.array([r['right'][str(2*n)] for r in rs]); N = len(rs)
        print('  %2d   %5d   |        %5.1f%%  %5.1f%%  %5.1f%%  %5.1f%%   (%5.1f%%, %5.1f%%)                                 |        %5.1f%%  %5.1f%%  %5.1f%%' % (
            n, N, *[100*(x2 > t).mean() for t in (0.01, 0.02, 0.05, 0.2)], 100*(l2 > 0.02).mean(), 100*(r2 > 0.02).mean(), *[100*(x4 > t).mean() for t in (0.01, 0.02, 0.05)]))
        res[str(n)] = dict(circuits=N, seeds=[min(r['seed'] for r in rs), max(r['seed'] for r in rs)], L2n={('above_%g' % t): float((x2 > t).mean()) for t in (0.01, 0.02, 0.05, 0.2)},
                           L4n={('above_%g' % t): float((x4 > t).mean()) for t in (0.01, 0.02, 0.05)}, left_above_2pct=float((l2 > 0.02).mean()), right_above_2pct=float((r2 > 0.02).mean()))
    return res

def compare(R, npair=3):
    """Edge model against the one-step scans of the full chain, circuit by circuit."""
    done = {(r['n'], r['seed'], r['R']) for r in jl(CMP)}; rows = jl(os.path.join(DATA, 'onestep_scan_haar.jsonl')) + jl(os.path.join(DATA, 'onestep_haar.jsonl'))
    seen = set()
    for r in rows:
        n, seed = r['n'], r['seed']
        if (n, seed, R) in done or (n, seed) in seen: continue
        seen.add((n, seed)); gates, n1 = svsim.haar_gates(n, seed); depths = [n, 2*n, 3*n, 4*n]
        ex, cl, cr = chain_excess(n, gates, R, depths, npair)
        rec = dict(n=n, seed=seed, R=R, npair=npair, edge={str(L): ex[L] for L in depths})
        with open(CMP, 'a') as f: f.write(json.dumps(rec) + '\n')
    print('wrote', CMP)

def compare_table():
    scan = {}
    for r in jl(os.path.join(DATA, 'onestep_scan_haar.jsonl')): scan[(r['n'], r['seed'])] = {m: (r['Dc2'][m*r['n']-1], r['Dc2_err'][m*r['n']-1]) for m in (2, 3, 4) if m*r['n'] <= r['lmax']}
    for r in jl(os.path.join(DATA, 'onestep_haar.jsonl')):
        m = r['L']/r['n']
        if m in (2, 4): scan.setdefault((r['n'], r['seed']), {})[int(m)] = (r['Dc2'], r['Dc2_err'])
    res = {}
    print('edge model against the one-step D<c_1^2> of the full chain (same gates)')
    print('  n   R  L/n  circuits   rank corr.   circuits with full-chain value > 1%: median and extreme ratio edge/full        > 2%: full, edge, both')
    for R in sorted({r['R'] for r in jl(CMP)}):
        for n in sorted({r['n'] for r in jl(CMP)}):
            for m in (2, 4):
                pts = [(scan[(r['n'], r['seed'])][m], r['edge'][str(m*n)]) for r in jl(CMP) if r['R'] == R and r['n'] == n and (n, r['seed']) in scan and m in scan[(n, r['seed'])]]
                if len(pts) < 8: continue
                full = np.array([p[0][0] for p in pts]); edge = np.array([p[1] for p in pts])
                from scipy.stats import spearmanr
                big = full > 0.01; ratio = edge[big]/full[big] if big.any() else np.array([np.nan])
                a, b = (full > 0.02), (edge > 0.02)
                print(' %2d  %2d   %d    %4d       %.3f        %3d circuits: median %.3f, range %.3f to %.3f                 %3d, %3d, %3d' % (
                    n, R, m, len(pts), spearmanr(full, edge)[0], big.sum(), np.median(ratio), ratio.min(), ratio.max(), a.sum(), b.sum(), (a & b).sum()))
                res['R%d_n%d_L%dn' % (R, n, m)] = dict(circuits=len(pts), spearman=float(spearmanr(full, edge)[0]), n_above_1pct=int(big.sum()),
                                                      ratio_median=float(np.median(ratio)), ratio_min=float(ratio.min()), ratio_max=float(ratio.max()),
                                                      above_2pct_full=int(a.sum()), above_2pct_edge=int(b.sum()), above_2pct_both=int((a & b).sum()))
    return res

# ------------------------------------------------------------------ ensemble of ends
def haar4(r):
    A = r.normal(size=(4, 4)) + 1j*r.normal(size=(4, 4)); q, Rm = np.linalg.qr(A); return q*(np.diag(Rm)/abs(np.diag(Rm)))

def ensemble(nends, R, lmax, npair=3, seed0=9*10**6):
    """Independent Haar-random ends (the gates on the bonds (0,1), (1,2), ..., (R-1,R) of a left end; the mirrored
    right end has the same distribution of gates). Stores S2[end, L-1, order], the sum over the npair pairs nearest
    the end of the squared correlator at every depth, for both orders of measurement: order 0 'inner qubit measured
    after the outer one' (left end of the chain), order 1 the reverse (right end)."""
    old = np.load(ENS) if os.path.exists(ENS) else None
    if old is not None and (int(old['R']) != R or old['S2'].shape[1] != lmax or int(old['npair']) != npair): raise SystemExit('edge_ensemble.npz has other settings; move it away first')
    c = list(old['S2']) if old is not None else []
    t = time.time()
    for e in range(len(c), nends):
        r = np.random.default_rng(seed0 + e); eg = [(i, haar4(r)) for i in list(range(0, R, 2)) + list(range(1, R, 2))]
        c.append((correlators(eg, R, lmax, npair)**2).sum(1))
        if (e + 1) % 50 == 0 or e + 1 == nends:
            np.savez_compressed(ENS, S2=np.array(c), R=R, seed0=seed0, npair=npair); print('%d ends  (%.0f s)' % (e + 1, time.time() - t), flush=True)

def decay_factor(S, lo, hi):
    """Decay factor per period of S(L) (sum of squared pair correlators), from a straight-line fit of log S over lo <= L <= hi."""
    L = np.arange(lo, hi + 1); y = np.log(np.maximum(S[..., lo-1:hi], 1e-300)); Lc = L - L.mean()
    return np.exp((y*Lc).sum(-1)/(Lc**2).sum())

def ensemble_table(ns=(10, 12, 14, 16, 18, 20, 24, 28, 32), draws=200000):
    z = np.load(ENS); S2 = z['S2']; E, lmax, _ = S2.shape; R = int(z['R'])      # S2 (ends, lmax, 2): sum of c^2 over the pairs near one end, as left end and as right end
    r = decay_factor(S2.sum(2), lmax//2, lmax)          # decay factor of c^2 per period, late window (the same for both orders)
    res = dict(ends=E, R=R, lmax=lmax)
    print('%d independent ends, R = %d. Decay factor r per period of the squared correlators near an end (fit over %d <= L <= %d):' % (E, R, lmax//2, lmax))
    q = np.quantile(r, [0.5, 0.75, 0.9, 0.95, 0.99]); print('  median %.3f, 75%% %.3f, 90%% %.3f, 95%% %.3f, 99%% %.3f, largest %.3f' % (*q, r.max()))
    res['r_quantiles'] = dict(zip(['50', '75', '90', '95', '99'], map(float, q))); res['r_max'] = float(r.max())
    print('  the excess of a circuit at L = k n grows with n if r > 2^(-1/k) at one of its two ends:')
    res['grows'] = {}
    for k in (2, 3, 4, 6, 8):
        p = float((r > 2**(-1.0/k)).mean()); pc = 1 - (1 - p)**2; se = np.sqrt(p*(1 - p)/E)
        print('    k = %d: r > %.3f in %.1f%% +- %.1f%% of the ends, %.1f%% of the circuits' % (k, 2**(-1.0/k), 100*p, 100*se, 100*pc)); res['grows'][str(k)] = dict(threshold=2**(-1.0/k), ends=p, ends_err=float(se), circuits=pc)
    rng = np.random.default_rng(1); i = rng.integers(0, E, draws); j = rng.integers(0, E, draws)
    print('edge-model D<c_1^2> of a chain of n qubits: two ends drawn independently (%d pairs of ends)' % draws)
    print('   n  | L = 2n: median   > 1%    > 2%    > 5%    > 20%  | L = 4n: median   > 1%    > 2%    > 5%    > 20%')
    res['chains'] = {}
    for n in ns:
        line = '  %2d  |' % n; res['chains'][str(n)] = {}
        for m in (2, 4):
            L = m*n
            if L > lmax: line += '   (beyond lmax)'; continue
            x = 2.0**n/n*(S2[i, L-1, 0] + S2[j, L-1, 1]); fr = [float((x > t).mean()) for t in (0.01, 0.02, 0.05, 0.2)]
            line += '        %.4f  %5.1f%%  %5.1f%%  %5.1f%%  %5.1f%%  |' % (np.median(x), *[100*f for f in fr])
            res['chains'][str(n)]['L%dn' % m] = dict(median=float(np.median(x)), above_1pct=fr[0], above_2pct=fr[1], above_5pct=fr[2], above_20pct=fr[3])
        print(line)
    return res

def figure(thr=0.02):
    """figs/fig_slow_fraction.pdf: (a) fraction of open-chain circuits with D<c_1^2> above thr at L = 2n and 4n against n;
    (b) fraction of ends whose squared end correlator decays more slowly than r^L."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    INK = '#222222'; GREY = '#8a8a8a'; C = {2: '#6a4ce2', 4: '#f47230'}
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.frameon': False, 'font.family': 'serif',
                         'mathtext.fontset': 'cm', 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.3))
    z = np.load(ENS); S2 = z['S2']; E, lmax = S2.shape[:2]; rng = np.random.default_rng(1); i = rng.integers(0, E, 200000); j = rng.integers(0, E, 200000)
    scan = {}
    for r in jl(os.path.join(DATA, 'onestep_scan_haar.jsonl')): scan.setdefault(r['n'], []).append(r)
    seeds_rows = jl(SEEDS)
    for m in (2, 4):
        ns = [n for n in range(10, 34, 2) if m*n <= lmax]
        a.plot(ns, [100*(2.0**n/n*(S2[i, m*n-1, 0] + S2[j, m*n-1, 1]) > thr).mean() for n in ns], '-', color=C[m], lw=1.0, zorder=2, label='edge model, random ends' if m == 2 else None)
        pts = [(n, np.mean([r['edge'][str(m*n)] > thr for r in seeds_rows if r['n'] == n]), sum(r['n'] == n for r in seeds_rows)) for n in sorted({r['n'] for r in seeds_rows})]
        a.errorbar([p[0] + 0.12 for p in pts], [100*p[1] for p in pts], [100*np.sqrt(max(p[1], 1.0/p[2])*(1 - p[1])/p[2]) for p in pts], fmt='o', mfc='white', color=C[m], ms=3.6, lw=0.8, zorder=3,
                   label='edge model, circuits of the paper' if m == 2 else None)
        pts = [(n, np.mean([r['Dc2'][m*n-1] > thr for r in rs]), len(rs)) for n, rs in sorted(scan.items()) if len(rs) >= 100]
        a.errorbar([p[0] - 0.12 for p in pts], [100*p[1] for p in pts], [100*np.sqrt(max(p[1], 1.0/p[2])*(1 - p[1])/p[2]) for p in pts], fmt='s', color=C[m], ms=3.6, lw=0.8, zorder=4,
                   label='one-step formula, full chain' if m == 2 else None)
        a.text(32.4, 100*(2.0**32/32*(S2[i, m*32-1, 0] + S2[j, m*32-1, 1]) > thr).mean() if m*32 <= lmax else 1, '$L=%dn$' % m, color=INK, fontsize=7, va='center')
    a.set_yscale('log'); a.set_ylim(0.08, 400); a.set_yticks([0.1, 1, 10, 100]); a.set_yticklabels(['0.1', '1', '10', '100']); a.set_xlim(9, 35.5); a.set_xticks(range(10, 34, 4))
    a.set_xlabel('number of qubits $n$'); a.set_ylabel('circuits with $D\\langle c_1^2\\rangle>%g$ (%%)' % thr); a.legend(loc='upper left', fontsize=6.5, handletextpad=0.4, borderaxespad=0.2); a.text(-0.17, 1.02, '(a)', transform=a.transAxes, fontsize=9)
    r = np.sort(decay_factor(S2.sum(2), lmax//2, lmax)); x = np.linspace(0.6, 1.0, 400); y = 100*(1 - np.searchsorted(r, x)/E)
    ok = x >= 0.75; b.plot(x[ok], y[ok], '-', color=INK, lw=1.0); b.plot(x[~ok], y[~ok], ls=(0, (2, 2)), color=GREY, lw=1.0)
    for k in (2, 3, 4, 8):
        t = 2**(-1.0/k); b.axvline(t, color=C.get(k, GREY), lw=0.6, zorder=1); b.text(t, 115, '$%dn$' % k, ha='center', va='bottom', fontsize=6.5, color=INK)
    b.set_yscale('log'); b.set_ylim(0.05, 100); b.set_yticks([0.1, 1, 10, 100]); b.set_yticklabels(['0.1', '1', '10', '100']); b.set_xlim(0.6, 1.0)
    b.set_xlabel('decay factor $r$ of $c_1^2$ per period'); b.set_ylabel('ends with a decay factor above $r$ (%)'); b.text(-0.2, 1.02, '(b)', transform=b.transAxes, fontsize=9)
    b.text(0.61, 0.07, 'dashed: not converged\nin the number of sites', fontsize=6, color=GREY, va='bottom')
    os.makedirs(os.path.join(HERE, 'figs'), exist_ok=True)
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, 'figs', 'fig_slow_fraction.' + ext), bbox_inches='tight', dpi=300)
    print('wrote figs/fig_slow_fraction.pdf, .png (%d ends)' % E)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('args', nargs='*', type=int); ap.add_argument('--R', type=int, default=8); ap.add_argument('--ends', type=int, default=2000)
    ap.add_argument('--lmax', type=int, default=128); a = ap.parse_args()
    if a.mode == 'check': sys.exit(0 if check() else 1)
    elif a.mode == 'compare': compare(a.R)
    elif a.mode == 'ensemble': ensemble(a.ends, a.R, a.lmax)
    elif a.mode == 'seeds': seeds(a.args[0], a.args[1], a.args[2], a.R)
    elif a.mode == 'table':
        res = dict(compare=compare_table() if os.path.exists(CMP) else {})
        res['seeds'] = seeds_table()
        if os.path.exists(ENS): res['ensemble'] = ensemble_table()
        json.dump(res, open(SUM, 'w'), indent=1); print('wrote', SUM)
    elif a.mode == 'figure': figure()
    else: raise SystemExit(__doc__)
