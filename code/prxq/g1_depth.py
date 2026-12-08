# G1c: depth between measurements. U = (brickwork period)^m. Typicality should need m >~ scrambling depth (~n in 1D).
import os
import sys, numpy as np
sys.path.insert(0, '.'); from g1_circuits import floquet, stats, record_corr, lin_share
fams = sys.argv[1].split(','); ns = [int(x) for x in sys.argv[2].split(',')]; mfac = [float(x) for x in sys.argv[3].split(',')]
for fam in fams:
    for n in ns:
        for mf in mfac:
            m = max(1, int(round(mf*n)))
            for seed in [1, 2, 3]:
                UF, Zs = floquet(fam, n, seed); U = np.linalg.matrix_power(UF, m); D = 2**n; V, I = stats(U, Zs, seed=seed)
                L = 8*n if fam == 'match' else 3*n; sh = lin_share(record_corr(U, Zs, L), L, V)
                pred = {'match': 1/(2*n-1), 'haar': 1/(D+1)}.get(fam, 2/(D+2))
                shp = (2*n-1)/(2*(2*n-2)) if fam == 'match' else (1/(D*D/4*pred) if fam != 'haar' else 1/((D*D/2)*pred))
                print(f"{fam:6s} n={n:2d} m={m:2d} seed={seed} V/pred={V/pred:.3f} I*2ln2/V={I*2*np.log(2)/V:.3f} share={sh*100:.1f}% (pred {shp*100:.1f}%)", flush=True)
