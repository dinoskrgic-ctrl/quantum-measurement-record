# Selection rule inside one fermion-parity sector (hardware starts in a fixed-parity product state).
# Prediction from theta(Gamma) = (-1)^{N(N-1)/2} Gamma: N = 0 mod 4 -> P_+(s) = P_+(-s); N = 2 mod 4 -> P_+(s) = P_-(-s).
import sys, itertools, numpy as np
sys.path.insert(0, '.'); from fastsyk import *
for N in (8, 10, 12):
    D = 2**(N//2); Bd = bdiag(N); Q = N//2; par = np.array([bin(i).count('1') & 1 for i in range(D)])
    for q in (2, 4, 6):
        U = unitary(syk_ham(N, q, 1), 0.5); L = 6
        def P(rho0, s):
            rho = rho0.copy()
            for t, st in enumerate(s):
                rho = U@rho@U.conj().T; m = (Bd[t % Q]*st > 0).astype(float); rho = (m[:, None]*rho)*m[None, :]
            return np.trace(rho).real
        rp = np.diag((par == 0).astype(float))/(D/2); rm = np.diag((par == 1).astype(float))/(D/2)
        worst_same = worst_cross = 0
        for s in itertools.product((1, -1), repeat=L):
            s = np.array(s); a = P(rp, s); worst_same = max(worst_same, abs(a-P(rp, -s))); worst_cross = max(worst_cross, abs(a-P(rm, -s)))
        print(f"N={N} (N mod 4 = {N%4}) q={q}: max|P+(s)-P+(-s)| = {worst_same:.1e}   max|P+(s)-P-(-s)| = {worst_cross:.1e}", flush=True)
