# Selection rule from a hardware product start |0...0>: window statistics at late time t are set by the averaged state
import os
# rho_bar(t) = Phi^t(rho0); the rule P(s) = P(-s) holds once rho_bar(t) has relaxed to the Theta-invariant fixed point.
import sys, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core')); from fastsyk import syk_ham, bdiag, unitary
def asym(N, q, seed=1, dt=1.0, k=4, times=(0, 2, 5, 10, 20, 40, 80, 160)):
    U = unitary(syk_ham(N, q, seed), dt); Bd = bdiag(N); Q = N//2; D = len(U); Ud = U.conj().T
    rho = np.zeros((D, D), complex); rho[0, 0] = 1; out = {}; t = 0
    for T in range(max(times)+1):
        if T in times:   # window of k bits starting at step T
            P = {}
            for s in itertools.product([1, -1], repeat=k):
                r = rho.copy()
                for j, sj in enumerate(s):
                    r = U@r@Ud; m = (Bd[(T+j) % Q]*sj > 0).astype(float); r = r*m[:, None]*m[None, :]
                P[s] = np.real(np.trace(r))
            out[T] = max(abs(P[s]-P[tuple(-x for x in s)]) for s in P)/max(P.values())
        rho = U@rho@Ud; m = Bd[T % Q] > 0; rho = rho*(m[:, None] == m[None, :])    # averaged (unconditioned) step
    return out
if __name__ == '__main__':
  for N, q in [(8, 2), (8, 6), (8, 4), (10, 2), (10, 6)]:
    print(N, q, {k: '%.1e' % v for k, v in asym(N, q).items()}, flush=True)
  for k in (5, 6): print('N10 q2 k%d' % k, {t: '%.1e' % v for t, v in asym(10, 2, k=k, times=(80, 160)).items()}, flush=True)
